package imagegen

import (
	"os"

	"github.com/ollama/ollama/internal/filesnapshot"
)

func conditioningFileStamp(file *os.File, info os.FileInfo) (string, bool) {
	return filesnapshot.Stamp(file, info)
}

func conditioningStampCanReuse(stamp string) bool {
	return filesnapshot.CanReuseStamp(stamp)
}
