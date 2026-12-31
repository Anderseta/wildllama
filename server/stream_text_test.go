package server

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestStreamTextEscapedReuse(t *testing.T) {
	var enc streamTextEncoder
	for _, text := range []string{"\n", "ação <tag>\\", strings.Repeat("&", 300), "x", "\x00\xff", "東京\u2028\t", "ok"} {
		frame := &api.ChatResponse{Model: "local", CreatedAt: time.Unix(1700000000, 123456789).UTC(),
			Message: api.Message{Role: "assistant", Content: text, Thinking: "\"plan\""}}
		want, err := json.Marshal(frame)
		if err != nil {
			t.Fatal(err)
		}
		got := enc.encode(frame)
		if !bytes.Equal(got, append(want, '\n')) || cap(enc.buf) > 2048+160 {
			t.Fatalf("mismatched text frame len=%d retained=%d", len(text), cap(enc.buf))
		}
	}
	if enc.encode(&api.GenerateResponse{Response: strings.Repeat("<", 342)}) != nil {
		t.Fatal("oversized escaped delta must use the general encoder")
	}
}

func TestStreamTextModelChanges(t *testing.T) {
	var enc streamTextEncoder
	for _, name := range []string{"", "first", "other", "other", "a\"bcd", "other", strings.Repeat("m", 512), "last"} {
		frame := &api.GenerateResponse{Model: name, Response: "ok"}
		got := enc.encode(frame)
		if strings.Contains(name, "\"") {
			if got != nil {
				t.Fatal("escaped model should use the general encoder")
			}
			continue
		}
		want, err := json.Marshal(frame)
		if err != nil || !bytes.Equal(got, append(want, '\n')) {
			t.Fatalf("wrong header for %q: %q", name, got)
		}
	}
}

// Populate optional fields one at a time. A newly added field must either
// reach the wire intact or force a fallback to the general encoder.
func TestStreamTextOptionalFields(t *testing.T) {
	chat := &api.ChatResponse{Message: api.Message{Role: "assistant", Content: "text"}}
	generate := &api.GenerateResponse{Response: "text"}
	var enc streamTextEncoder
	for _, tc := range []struct{ frame, fields any }{
		{chat, chat}, {chat, &chat.Message}, {chat, &chat.Metrics},
		{generate, generate}, {generate, &generate.Metrics},
	} {
		if enc.encode(tc.frame) == nil {
			t.Fatalf("ordinary %T delta missed the compact encoder", tc.frame)
		}
		fields := reflect.ValueOf(tc.fields).Elem()
		for i := range fields.NumField() {
			field := fields.Type().Field(i)
			if !strings.Contains(field.Tag.Get("json"), ",omitempty") {
				continue
			}
			v := fields.Field(i)
			switch v.Kind() {
			case reflect.String:
				v.SetString("value")
			case reflect.Bool:
				v.SetBool(true)
			case reflect.Int, reflect.Int64:
				v.SetInt(1)
			case reflect.Pointer:
				v.Set(reflect.New(v.Type().Elem()))
			case reflect.Slice:
				v.Set(reflect.MakeSlice(v.Type(), 1, 1))
			default:
				t.Fatalf("add a nonzero fixture for %T.%s", tc.fields, field.Name)
			}
			if got := enc.encode(tc.frame); got != nil {
				want, err := json.Marshal(tc.frame)
				if err != nil || !bytes.Equal(got, append(want, '\n')) {
					t.Errorf("%T lost %T.%s", tc.frame, tc.fields, field.Name)
				}
			}
			v.SetZero()
		}
	}
}
