package parsers

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
)

// OLMo and LFM2 share Python-style calls but use different tag names,
// escaping rules and collection syntax.
// Keep a byte cursor into just the pending group. Literal delimiters in
// quoted source code must not close it, including across delta boundaries.
type pythonGroupEnd struct {
	cursor int
	quote  pythonQuote
}

type pythonQuote struct {
	mark    byte
	escaped bool
}

func (q *pythonQuote) consume(c byte) bool {
	if q.mark == 0 {
		if c != '\'' && c != '"' {
			return false
		}
		q.mark = c
	} else if q.escaped {
		q.escaped = false
	} else if c == '\\' {
		q.escaped = true
	} else if c == q.mark {
		q.mark = 0
	}
	return true
}

func (p *pythonGroupEnd) find(s, closingTag string) int {
	for p.cursor < len(s) {
		i := p.cursor
		if !p.quote.consume(s[i]) && s[i] == closingTag[0] {
			if strings.HasPrefix(s[i:], closingTag) {
				*p = pythonGroupEnd{}
				return i
			}
			if strings.HasPrefix(closingTag, s[i:]) {
				break
			}
		}
		p.cursor++
	}
	return -1
}

// Scan ASCII separators by byte offset and keep the original UTF-8 spans.
// Validate quotes and paired delimiters before descending into nested values.
func splitPythonFields(s string, separator byte) ([]string, error) {
	var parts []string
	var q pythonQuote
	var close [128]byte
	start, depth := 0, 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if q.consume(c) {
			continue
		}
		switch c {
		case '(', '[', '{':
			if depth == len(close) {
				return nil, fmt.Errorf("tool argument nesting too deep")
			}
			switch c {
			case '(':
				close[depth] = ')'
			case '[':
				close[depth] = ']'
			case '{':
				close[depth] = '}'
			}
			depth++
		case ')', ']', '}':
			if depth == 0 || close[depth-1] != c {
				return nil, fmt.Errorf("mismatched delimiters in tool arguments")
			}
			depth--
		case separator:
			if depth != 0 {
				continue
			}
			part := strings.TrimSpace(s[start:i])
			if part == "" {
				return nil, fmt.Errorf("empty tool argument")
			}
			parts = append(parts, part)
			start = i + 1
		}
	}
	if depth != 0 || q.mark != 0 {
		return nil, fmt.Errorf("unterminated tool argument")
	}
	if tail := strings.TrimSpace(s[start:]); tail != "" {
		parts = append(parts, tail)
	} else if separator == ':' {
		return nil, fmt.Errorf("missing tool object value")
	}
	return parts, nil
}

func pythonQuotedBody(s string) (string, error) {
	if len(s) < 2 || s[0] != '"' && s[0] != '\'' {
		return "", fmt.Errorf("invalid quoted tool string")
	}
	var q pythonQuote
	for i := 0; i < len(s); i++ {
		q.consume(s[i])
		if q.mark == 0 {
			if i != len(s)-1 {
				return "", fmt.Errorf("trailing text in quoted tool string")
			}
			return s[1:i], nil
		}
	}
	return "", fmt.Errorf("unterminated tool string")
}

func pythonNumberOrText(s string) (any, error) {
	if i, err := strconv.ParseInt(s, 10, 64); err == nil {
		return i, nil
	} else if errors.Is(err, strconv.ErrRange) {
		if json.Valid([]byte(s)) {
			return json.Number(s), nil
		}
		return nil, fmt.Errorf("invalid tool integer")
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil || errors.Is(err, strconv.ErrRange) {
		if math.IsInf(f, 0) || math.IsNaN(f) {
			return nil, fmt.Errorf("non-finite tool value")
		}
		if (len(s) >= 16 || math.Abs(f) < 0x1p-1022) && json.Valid([]byte(s)) {
			return api.ToolArgumentNumbers(json.Number(s)), nil
		}
		return f, nil
	}
	// Retain support for unquoted string values.
	return s, nil
}
