package thinking

import (
	"strconv"
	"strings"
	"testing"
)

func TestTemplateControlsHistoryBounds(t *testing.T) {
	var set *templateAnalyses
	for i := range 40 {
		set = set.prepend(&templateAnalysis{source: strconv.Itoa(i)})
	}
	if set.find("23") != nil || set.find("24") == nil || set.find("39") == nil || set.find("24 ") != nil {
		t.Fatal("expected the last 16 exact sources")
	}
	large := strings.Repeat("a", templateSourceLimit)
	set = set.prepend(&templateAnalysis{source: large})
	if set.find(large) == nil || set[1] != nil {
		t.Fatal("maximum source should be retained alone")
	}
	if TemplateControls(large+"x") != nil {
		t.Fatal("oversized source accepted")
	}
}
