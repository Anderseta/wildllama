package server

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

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
