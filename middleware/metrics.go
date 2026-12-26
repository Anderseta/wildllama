package middleware

import "github.com/ollama/ollama/api"

// Counts within one generation are cumulative and can arrive in different
// frames. Keep just these counters, not the last token or its backing buffers.
type streamUsage struct {
	PromptEvalCount, EvalCount int
	cached                     *int
}

func (u *streamUsage) observe(m api.Metrics) {
	u.PromptEvalCount = max(u.PromptEvalCount, m.PromptEvalCount)
	u.EvalCount = max(u.EvalCount, m.EvalCount)
	if c := m.PromptEvalCachedCount; c != nil {
		if u.cached == nil {
			u.cached = new(int)
		}
		*u.cached = max(*u.cached, *c)
	}
}

func (u *streamUsage) apply(m *api.Metrics) {
	m.PromptEvalCount, m.EvalCount = u.PromptEvalCount, u.EvalCount
	m.PromptEvalCachedCount = u.cached
}

func optionalIntValue(v *int) int {
	if v == nil {
		return 0
	}
	return *v
}

func addOptionalInts(a, b *int) *int {
	if a == nil && b == nil {
		return nil
	}
	value := optionalIntValue(a) + optionalIntValue(b)
	return &value
}
