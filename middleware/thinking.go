package middleware

import (
	"github.com/ollama/ollama/types/model"
)

// ThinkingLookup identifies models whose generic renderer resolves named efforts.
// A nil result keeps the existing compatibility conversion for that model.
type ThinkingLookup func(string) *model.Thinking

func modelThinking(lookups []ThinkingLookup, name string, needed bool) *model.Thinking {
	if !needed || len(lookups) == 0 || lookups[0] == nil {
		return nil
	}
	return lookups[0](name)
}

// OpenAI reasoning_effort reserves "none" for a boolean off request. An
// explicit Responses think string is instead interpreted as a native level.
func needsOpenAIThinking(effort string, override *model.ThinkValue) bool {
	if override != nil {
		return override.IsString()
	}
	return effort != "" && effort != "none"
}
