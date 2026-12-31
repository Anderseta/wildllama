package llm

import (
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
	"unicode"
)

// Only the model's closing markers and the collision-free rule prefix
// determine the automaton. Never retain a request's format or prompt here.
var thinkingRuleCache = newSchemaGrammarCache(16, 64<<10)

// thinkingGrammar returns a grammar that leaves the text before any of the
// closings unconstrained, then constrains what follows the first complete
// closing to the root of the format grammar. The response may end before any
// closing. A closing that is a prefix of another ends the thinking as soon
// as it is complete.
func thinkingGrammar(closings []string, format string) string {
	// The rules added here take a prefix no rule of the format grammar starts
	// with.
	prefix := "ollama-"
	for strings.Contains(format, prefix) && grammarHasRulePrefix(format, prefix) {
		prefix += "ollama-"
	}
	rules := thinkingRuleCache.thinkingRules(closings, prefix)
	return joinGrammarRules(rules, format, "root", prefix+"format")
}

func (c *schemaGrammarCache) thinkingRules(closings []string, prefix string) string {
	// The generated prefix never contains NUL. Markers can contain any
	// byte, including NUL, so record their exact lengths and order.
	const maxKey = 1024
	if len(prefix) >= maxKey {
		return buildThinkingRules(closings, prefix)
	}
	var scratch [128]byte
	key := append(scratch[:0], prefix...)
	key = append(key, 0)
	for _, marker := range closings {
		if len(key)+len(marker)+binary.MaxVarintLen16 > maxKey {
			return buildThinkingRules(closings, prefix)
		}
		key = binary.AppendUvarint(key, uint64(len(marker)))
		key = append(key, marker...)
	}
	k := schemaGrammarKey{schema: string(key)}
	c.mu.Lock()
	rules, ok := c.getLocked(k)
	c.mu.Unlock()
	if ok {
		return rules
	}

	// Build outside the lock. Concurrent misses may insert equivalent
	// immutable rules, which putLocked already accounts for once.
	rules = buildThinkingRules(closings, prefix)
	c.mu.Lock()
	c.putLocked(k, rules)
	c.mu.Unlock()
	return rules
}

func buildThinkingRules(closings []string, prefix string) string {
	thinking, formatted := prefix+"thinking-", prefix+"format"
	a := newClosingAutomaton(closings)
	var b strings.Builder
	fmt.Fprintf(&b, "root ::= %s0\n", thinking)
	for state := range a.states {
		fmt.Fprintf(&b, "%s%d ::=", thinking, state)
		var matching, terminal []rune
		next := map[int][]rune{}
		for _, r := range a.alphabet {
			to, done := a.next(state, r)
			if done {
				terminal = append(terminal, r)
			} else if to != 0 {
				next[to] = append(next[to], r)
			}
			if done || to != 0 {
				matching = append(matching, r)
			}
		}
		// Any other character restarts the search from the empty prefix.
		fmt.Fprintf(&b, " | %s %s0", gbnfCharClass(matching, true), thinking)
		for to := range a.states {
			if rs := next[to]; len(rs) > 0 {
				fmt.Fprintf(&b, " | %s %s%d", gbnfCharClass(rs, false), thinking, to)
			}
		}
		if len(terminal) > 0 {
			fmt.Fprintf(&b, " | %s %s", gbnfCharClass(terminal, false), formatted)
		}
		b.WriteByte('\n')
	}
	return b.String()
}

// closingAutomaton is the Aho-Corasick automaton over the closings: each
// state is a proper prefix of a closing, state 0 the empty one.
type closingAutomaton struct {
	closings []string
	states   []string
	index    map[string]int
	alphabet []rune
}

func newClosingAutomaton(closings []string) *closingAutomaton {
	a := &closingAutomaton{closings: closings, index: map[string]int{}}
	add := func(prefix string) {
		if _, ok := a.index[prefix]; !ok {
			a.index[prefix] = len(a.states)
			a.states = append(a.states, prefix)
		}
	}
	add("")
	for _, closing := range closings {
		for i := range closing {
			add(closing[:i])
		}
		for _, r := range closing {
			if !slices.Contains(a.alphabet, r) {
				a.alphabet = append(a.alphabet, r)
			}
		}
	}
	slices.Sort(a.alphabet)
	return a
}

// next returns the state after reading r in state, or done when the text
// read so far ends with a closing.
func (a *closingAutomaton) next(state int, r rune) (to int, done bool) {
	s := a.states[state] + string(r)
	for _, closing := range a.closings {
		if strings.HasSuffix(s, closing) {
			return 0, true
		}
	}
	for i := range s {
		if to, ok := a.index[s[i:]]; ok {
			return to, false
		}
	}
	return 0, false
}

func gbnfCharClass(rs []rune, negate bool) string {
	var b strings.Builder
	b.WriteByte('[')
	if negate {
		b.WriteByte('^')
	}
	for _, r := range rs {
		switch {
		case r > unicode.MaxASCII || !unicode.IsPrint(r) || strings.ContainsRune(`]\^-`, r):
			fmt.Fprintf(&b, `\U%08X`, r)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte(']')
	return b.String()
}

// Emit the two grammars into the same allocation. Rename only rule names
// in the format grammar, never a reference in the generated prefix.
func joinGrammarRules(prefix, grammar, from, to string) string {
	var b strings.Builder
	b.Grow(len(prefix) + len(grammar) + len(to))
	b.WriteString(prefix)
	scanGrammar(grammar, func(text string, name bool) {
		if name && text == from {
			text = to
		}
		b.WriteString(text)
	})
	return b.String()
}

func grammarHasRulePrefix(grammar, prefix string) bool {
	found := false
	scanGrammar(grammar, func(text string, name bool) {
		found = found || name && strings.HasPrefix(text, prefix)
	})
	return found
}

// scanGrammar splits a grammar into rule names and everything else. Comments,
// quoted strings and character classes are passed whole, so a word inside
// them is never taken for a name.
func scanGrammar(grammar string, fn func(text string, name bool)) {
	isName := func(c byte) bool {
		return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '-' || c == '_'
	}
	for i := 0; i < len(grammar); {
		start := i
		switch c := grammar[i]; {
		case c == '#':
			for i < len(grammar) && grammar[i] != '\n' {
				i++
			}
		case c == '"' || c == '[':
			end := byte('"')
			if c == '[' {
				end = ']'
			}
			for i++; i < len(grammar) && grammar[i] != end; i++ {
				if grammar[i] == '\\' {
					i++
				}
			}
			i = min(i+1, len(grammar))
		case isName(c):
			for i < len(grammar) && isName(grammar[i]) {
				i++
			}
			fn(grammar[start:i], true)
			continue
		default:
			i++
		}
		fn(grammar[start:i], false)
	}
}
