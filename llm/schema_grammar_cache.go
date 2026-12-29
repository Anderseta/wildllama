package llm

import (
	"container/list"
	"context"
	"errors"
	"sync"
)

const (
	schemaGrammarsSize     = 64
	schemaGrammarsMaxBytes = 8 << 20
)

// Share the budget across native children, not the converted grammars.
// Companions can use different llama.cpp builds and grammar syntax.
var schemaGrammars = newSchemaGrammarCache(schemaGrammarsSize, schemaGrammarsMaxBytes)

// The completion channel identifies exactly one native process without
// keeping a model, the command or its environment alive.
type schemaGrammarKey struct {
	child  <-chan struct{}
	schema string
}

type schemaGrammar struct {
	key     schemaGrammarKey
	grammar string
}

type schemaConversion struct {
	ready   chan struct{}
	grammar string
	err     error
}

type schemaGrammarCache struct {
	mu         sync.Mutex
	entries    map[schemaGrammarKey]*list.Element
	converting map[schemaGrammarKey]*schemaConversion
	order      list.List
	bytes      int
	maxEntries int
	maxBytes   int
}

func newSchemaGrammarCache(maxEntries, maxBytes int) *schemaGrammarCache {
	return &schemaGrammarCache{
		entries:    make(map[schemaGrammarKey]*list.Element),
		converting: make(map[schemaGrammarKey]*schemaConversion),
		maxEntries: maxEntries, maxBytes: maxBytes,
	}
}

func (c *schemaGrammarCache) getLocked(key schemaGrammarKey) (string, bool) {
	if e, ok := c.entries[key]; ok {
		c.order.MoveToFront(e)
		return e.Value.(*schemaGrammar).grammar, true
	}
	return "", false
}

func (c *schemaGrammarCache) removeLocked(e *list.Element) {
	item := e.Value.(*schemaGrammar)
	c.bytes -= len(item.key.schema) + len(item.grammar)
	delete(c.entries, item.key)
	c.order.Remove(e)
}

// A replacement runner cannot use any of this child's conversions.
func (c *schemaGrammarCache) retire(child <-chan struct{}) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for key, e := range c.entries {
		if key.child == child {
			c.removeLocked(e)
		}
	}
}

func (c *schemaGrammarCache) putLocked(key schemaGrammarKey, grammar string) {
	select {
	case <-key.child:
		// The native reply may race with retirement.
		return
	default:
	}
	if e, ok := c.entries[key]; ok {
		c.order.MoveToFront(e)
		return
	}
	if c.maxEntries <= 0 || len(key.schema) > c.maxBytes || len(grammar) > c.maxBytes-len(key.schema) {
		return
	}
	cost := len(key.schema) + len(grammar)
	for len(c.entries) >= c.maxEntries || c.bytes > c.maxBytes-cost {
		c.removeLocked(c.order.Back())
	}
	c.entries[key] = c.order.PushFront(&schemaGrammar{key: key, grammar: grammar})
	c.bytes += cost
}

func (c *schemaGrammarCache) getOrConvert(ctx context.Context, key schemaGrammarKey, convert func() (string, error)) (string, error) {
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		select {
		case <-key.child:
			return "", errRunnerClosed
		default:
		}
		c.mu.Lock()
		if grammar, ok := c.getLocked(key); ok {
			c.mu.Unlock()
			return grammar, nil
		}
		if active := c.converting[key]; active != nil {
			c.mu.Unlock()
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-key.child:
				return "", errRunnerClosed
			case <-active.ready:
			}
			// A caller's cancellation must not fail another request.
			if errors.Is(active.err, context.Canceled) || errors.Is(active.err, context.DeadlineExceeded) {
				continue
			}
			if err := ctx.Err(); err != nil {
				return "", err
			}
			return active.grammar, active.err
		}
		active := &schemaConversion{ready: make(chan struct{})}
		c.converting[key] = active
		c.mu.Unlock()

		// Never hold the LRU lock across a native HTTP call. Wake waiters
		// even if the owner exits before the conversion returns.
		active.err = context.Canceled
		defer func() {
			c.mu.Lock()
			delete(c.converting, key)
			if active.err == nil {
				c.putLocked(key, active.grammar)
			}
			close(active.ready)
			c.mu.Unlock()
		}()
		active.grammar, active.err = convert()
		return active.grammar, active.err
	}
}
