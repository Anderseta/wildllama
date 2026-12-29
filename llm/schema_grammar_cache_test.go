package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
)

func (c *schemaGrammarCache) get(schema string) (string, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.getLocked(schemaGrammarKey{schema: schema})
}

func (c *schemaGrammarCache) put(schema, grammar string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.putLocked(schemaGrammarKey{schema: schema}, grammar)
}

func assertSchemaCacheAccounting(t *testing.T, cache *schemaGrammarCache) {
	t.Helper()
	cache.mu.Lock()
	defer cache.mu.Unlock()
	if cache.order.Len() != len(cache.entries) || len(cache.entries) > cache.maxEntries {
		t.Fatalf("cache has %d list entries and %d map entries, limit %d", cache.order.Len(), len(cache.entries), cache.maxEntries)
	}
	bytes := 0
	for e := cache.order.Front(); e != nil; e = e.Next() {
		value := e.Value.(*schemaGrammar)
		if cache.entries[value.key] != e {
			t.Fatal("cache index does not match its LRU list")
		}
		bytes += len(value.key.schema) + len(value.grammar)
	}
	if bytes != cache.bytes || bytes > cache.maxBytes {
		t.Fatalf("cache payload bytes = %d, accounted = %d, limit = %d", bytes, cache.bytes, cache.maxBytes)
	}
}

func TestSchemaGrammarCacheByteBudget(t *testing.T) {
	cache := newSchemaGrammarCache(64, 16)
	cache.put("a", "aaaa") // five bytes
	cache.put("b", "bbbb") // five bytes
	cache.put("c", "cccc") // five bytes
	if grammar, ok := cache.get("a"); !ok || grammar != "aaaa" {
		t.Fatal("cache hit lost its value")
	}
	cache.put("d", "dddddd") // seven bytes, requiring two oldest evictions
	for _, schema := range []string{"b", "c"} {
		if _, ok := cache.get(schema); ok {
			t.Fatalf("old entry %q was not evicted for the byte budget", schema)
		}
	}
	for _, schema := range []string{"a", "d"} {
		if _, ok := cache.get(schema); !ok {
			t.Fatalf("recent entry %q was evicted", schema)
		}
	}
	assertSchemaCacheAccounting(t, cache)
	if cache.bytes != 12 {
		t.Fatalf("payload bytes = %d, want 12", cache.bytes)
	}

	// A duplicate completion must not replace or charge an existing immutable
	// conversion twice, even if its new value would exceed the whole budget.
	cache.put("a", strings.Repeat("ignored", 10))
	if grammar, ok := cache.get("a"); !ok || grammar != "aaaa" {
		t.Fatal("duplicate insertion replaced the first conversion")
	}
	if cache.bytes != 12 {
		t.Fatalf("duplicate insertion changed payload bytes to %d", cache.bytes)
	}
	cache.put("oversized", strings.Repeat("large", 10))
	assertSchemaCacheAccounting(t, cache)
	if len(cache.entries) != 2 {
		t.Fatal("oversized conversion displaced useful cached entries")
	}
}

func TestSchemaGrammarCacheEntryBudget(t *testing.T) {
	cache := newSchemaGrammarCache(2, 1024)
	cache.put("a", "aaa")
	cache.put("b", "bbb")
	cache.get("a")
	cache.put("c", "ccc")
	if _, ok := cache.get("b"); ok {
		t.Fatal("entry limit did not evict the least recently used entry")
	}
	assertSchemaCacheAccounting(t, cache)
}

func TestSchemaGrammarCacheRetiresOnlyExitedChild(t *testing.T) {
	cache := newSchemaGrammarCache(8, 128)
	first, second := make(chan struct{}), make(chan struct{})
	for _, child := range []chan struct{}{first, second} {
		for _, schema := range []string{"a", "b"} {
			if _, err := cache.getOrConvert(t.Context(), schemaGrammarKey{child, schema}, func() (string, error) {
				return "ok", nil
			}); err != nil {
				t.Fatal(err)
			}
		}
	}
	_, err := cache.getOrConvert(t.Context(), schemaGrammarKey{first, "late"}, func() (string, error) {
		close(first)
		cache.retire(first)
		return "late", nil
	})
	if err != nil || cache.bytes != 6 || len(cache.entries) != 2 || len(cache.converting) != 0 {
		t.Fatalf("retired cache: %d entries, %d bytes, error %v", len(cache.entries), cache.bytes, err)
	}
	for key := range cache.entries {
		if key.child != second {
			t.Fatal("retired process retained in grammar cache")
		}
	}
	assertSchemaCacheAccounting(t, cache)
}

func TestSchemaGrammarIsBoundToNativeConverter(t *testing.T) {
	previous := schemaGrammars
	schemaGrammars = newSchemaGrammarCache(64, 4096)
	t.Cleanup(func() { schemaGrammars = previous })
	schema := json.RawMessage(`{"type":"object"}`)
	var conversions atomic.Int32
	newRunner := func(grammar string) *llamaServerRunner {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conversions.Add(1)
			json.NewEncoder(w).Encode(map[string]string{"generation_settings/grammar": grammar})
		}))
		t.Cleanup(server.Close)
		return &llamaServerRunner{port: server.Listener.Addr().(*net.TCPAddr).Port, done: make(chan struct{})}
	}
	first, second := newRunner("first"), newRunner("second")
	for range 2 {
		for _, tc := range []struct {
			runner *llamaServerRunner
			want   string
		}{{first, "first"}, {second, "second"}} {
			if got, err := tc.runner.schemaGrammar(t.Context(), schema); err != nil || got != tc.want {
				t.Fatalf("converter returned %q, %v, want %q", got, err, tc.want)
			}
		}
	}
	if conversions.Load() != 2 {
		t.Fatalf("expected one conversion per child, got %d", conversions.Load())
	}
	assertSchemaCacheAccounting(t, schemaGrammars)
}

func TestSchemaGrammarCacheUncachedConversion(t *testing.T) {
	schema := `{"type":"string"}`
	grammar := `root ::= "complete-original-grammar"`
	var conversions atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conversions.Add(1)
		var body struct {
			Schema json.RawMessage `json:"json_schema"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || string(body.Schema) != schema {
			t.Errorf("native conversion request did not retain schema: %s, error %v", body.Schema, err)
		}
		json.NewEncoder(w).Encode(map[string]string{"generation_settings/grammar": grammar})
	}))
	defer server.Close()
	runner := &llamaServerRunner{port: server.Listener.Addr().(*net.TCPAddr).Port}
	cache := newSchemaGrammarCache(64, len(schema)+len(grammar)-1)
	for range 2 {
		got, err := cache.getOrConvert(t.Context(), schemaGrammarKey{schema: schema}, func() (string, error) {
			return runner.convertSchemaGrammar(t.Context(), json.RawMessage(schema))
		})
		if err != nil || got != grammar {
			t.Fatalf("oversized conversion changed: %q, %v", got, err)
		}
	}
	if conversions.Load() != 2 || len(cache.entries) != 0 || cache.bytes != 0 {
		t.Fatalf("oversized conversion retained: calls %d, entries %d, bytes %d", conversions.Load(), len(cache.entries), cache.bytes)
	}
	assertSchemaCacheAccounting(t, cache)
}

func TestSchemaGrammarCacheConversionErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{"native_error", http.StatusBadRequest, `{"error":"invalid schema"}`},
		{"invalid_json", http.StatusOK, "{"},
		{"missing_grammar", http.StatusOK, "{}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if calls.Add(1) == 1 {
					w.WriteHeader(tc.status)
					fmt.Fprint(w, tc.body)
					return
				}
				json.NewEncoder(w).Encode(map[string]string{"generation_settings/grammar": "root ::= \"ok\""})
			}))
			defer server.Close()
			runner := &llamaServerRunner{port: server.Listener.Addr().(*net.TCPAddr).Port}
			cache := newSchemaGrammarCache(64, 1024)
			key := `{"type":"object"}`
			convert := func() (string, error) { return runner.convertSchemaGrammar(t.Context(), json.RawMessage(key)) }
			if _, err := cache.getOrConvert(t.Context(), schemaGrammarKey{schema: key}, convert); err == nil {
				t.Fatal("failed native conversion did not return an error")
			}
			if len(cache.entries) != 0 || cache.bytes != 0 {
				t.Fatal("failed conversion was cached")
			}
			for range 2 {
				if got, err := cache.getOrConvert(t.Context(), schemaGrammarKey{schema: key}, convert); err != nil || got != `root ::= "ok"` {
					t.Fatalf("recovered conversion = %q, %v", got, err)
				}
			}
			if calls.Load() != 2 {
				t.Fatalf("native conversion called %d times, want failed call then one successful cached call", calls.Load())
			}
			assertSchemaCacheAccounting(t, cache)
		})
	}
	cache := newSchemaGrammarCache(2, 16)
	failure := errors.New("request canceled")
	if _, err := cache.getOrConvert(t.Context(), schemaGrammarKey{schema: "schema"}, func() (string, error) { return "", failure }); !errors.Is(err, failure) {
		t.Fatalf("conversion error changed: %v", err)
	}
}

func TestSchemaGrammarCacheConcurrentInsertion(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := newSchemaGrammarCache(8, 256)
		const workers = 32
		var calls atomic.Int32
		release := make(chan struct{})
		key := schemaGrammarKey{schema: "same schema"}
		var wait sync.WaitGroup
		for range workers {
			wait.Go(func() {
				value, err := cache.getOrConvert(t.Context(), key, func() (string, error) {
					calls.Add(1)
					<-release
					return "same grammar", nil
				})
				if err != nil || value != "same grammar" {
					t.Errorf("concurrent conversion = %q, %v", value, err)
				}
			})
		}
		synctest.Wait()
		if calls.Load() != 1 {
			t.Errorf("concurrent requests started %d conversions", calls.Load())
		}
		// Another schema must be able to convert before the owner returns.
		if _, err := cache.getOrConvert(t.Context(), schemaGrammarKey{schema: "other"}, func() (string, error) {
			return "other grammar", nil
		}); err != nil {
			t.Error(err)
		}
		close(release)
		wait.Wait()
		if len(cache.converting) != 0 || len(cache.entries) != 2 || cache.bytes != len("same schema")+len("same grammar")+len("other")+len("other grammar") {
			t.Fatal("shared conversion left a pending request or incorrect accounting")
		}
		assertSchemaCacheAccounting(t, cache)
	})
}

func TestSchemaGrammarCacheCancellationIsLocal(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := newSchemaGrammarCache(8, 256)
		child := make(chan struct{})
		key := schemaGrammarKey{child: child, schema: "one"}
		owner, abandon := context.WithCancel(t.Context())
		waiter, stopWaiting := context.WithCancel(t.Context())
		first := make(chan error, 1)
		go func() {
			_, err := cache.getOrConvert(owner, key, func() (string, error) {
				<-owner.Done()
				return "", owner.Err()
			})
			first <- err
		}()
		synctest.Wait()
		second := make(chan error, 1)
		go func() {
			_, err := cache.getOrConvert(waiter, key, func() (string, error) {
				return "", errors.New("cancelled waiter started conversion")
			})
			second <- err
		}()
		third := make(chan string, 1)
		go func() {
			value, err := cache.getOrConvert(t.Context(), key, func() (string, error) {
				return "retry", nil
			})
			if err != nil {
				t.Error(err)
			}
			third <- value
		}()
		synctest.Wait()
		stopWaiting()
		if err := <-second; !errors.Is(err, context.Canceled) {
			t.Error("waiter cancellation", err)
		}
		abandon()
		if err := <-first; !errors.Is(err, context.Canceled) {
			t.Error("owner cancellation", err)
		}
		if got := <-third; got != "retry" {
			t.Error("other request lost its conversion", got)
		}
		close(child)
		if _, err := cache.getOrConvert(t.Context(), key, nil); !errors.Is(err, errRunnerClosed) {
			t.Error("served a closed child", err)
		}
	})
}

func TestSchemaGrammarCacheConcurrentEviction(t *testing.T) {
	cache := newSchemaGrammarCache(8, 256)
	const workers = 32
	var wait sync.WaitGroup
	// Exercise eviction and lookup concurrently as well as duplicate publication.
	for worker := range workers {
		wait.Add(1)
		go func() {
			defer wait.Done()
			for step := range 32 {
				key := fmt.Sprintf("schema-%d", (worker+step)%16)
				cache.put(key, "grammar-"+key)
				if value, ok := cache.get(key); ok && value != "grammar-"+key {
					t.Errorf("cache value changed for %q: %q", key, value)
				}
			}
		}()
	}
	wait.Wait()
	assertSchemaCacheAccounting(t, cache)
}
