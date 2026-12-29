package server

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"hash"
	"image"
	"image/jpeg"
	"image/png"
	"io"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"golang.org/x/image/webp"
)

const imageUploadLimit = 48 << 20

// Upload validation may expand a compact image into a large pixel buffer.
// Stop reading when the request is abandoned, including file/hash reads after
// the HTTP body has already completed. No decoder mode or image bytes change.
type imageRequestReader struct {
	ctx    context.Context
	reader io.Reader
}

func (r imageRequestReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	n, err := r.reader.Read(p)
	if cancelled := r.ctx.Err(); cancelled != nil {
		return n, cancelled
	}
	return n, err
}

func (asset imageAssetRecord) relativePath() string {
	if asset.Input {
		return filepath.Join("inputs", asset.JobID, asset.Filename)
	}
	return filepath.Join(asset.JobID, asset.Filename)
}

func imageDecodeConfig(reader io.Reader, kind string) (image.Config, error) {
	switch kind {
	case "image/png":
		return png.DecodeConfig(reader)
	case "image/jpeg":
		return jpeg.DecodeConfig(reader)
	case "image/webp":
		return webp.DecodeConfig(reader)
	}
	return image.Config{}, errors.New("unsupported image media type")
}

func imageDecode(reader io.Reader, kind string) (image.Image, error) {
	switch kind {
	case "image/png":
		return png.Decode(reader)
	case "image/jpeg":
		return jpeg.Decode(reader)
	case "image/webp":
		return webp.Decode(reader)
	}
	return nil, errors.New("unsupported image media type")
}

func openImageAsset(asset imageAssetRecord) (*os.File, error) {
	file, _, err := openImageAssetFile(asset)
	return file, err
}

// Legacy records do not have a file stamp. New uploads and results keep
// the size and modification time of the same file that was validated.
func (asset imageAssetRecord) matchesFile(info os.FileInfo) bool {
	return info.Mode().IsRegular() && (asset.Bytes == 0 || asset.Bytes == info.Size()) &&
		(asset.ModifiedNS == 0 || asset.ModifiedNS == info.ModTime().UnixNano())
}

// The gallery uses the inexpensive file stamp. Hash the validated output
// once at publication, and compare its contents only for destructive cleanup.
func imageContentSHA256(file *os.File, info os.FileInfo) (string, error) {
	digest := sha256.New()
	n, err := io.Copy(digest, io.LimitReader(file, info.Size()+1))
	if err != nil {
		return "", err
	}
	after, err := file.Stat()
	if err != nil {
		return "", err
	}
	if n != info.Size() || n != after.Size() || !info.ModTime().Equal(after.ModTime()) {
		return "", errImageAssetChanged
	}
	return hex.EncodeToString(digest.Sum(nil)), nil
}

func openImageAssetFile(asset imageAssetRecord) (*os.File, os.FileInfo, error) {
	if !imageSafeID(asset.JobID) || !validImageAssetFilename(asset.Filename, asset.Input) {
		return nil, nil, errors.New("invalid image asset identity")
	}
	root, err := os.OpenRoot(asset.OutputRoot)
	if err != nil {
		return nil, nil, err
	}
	defer root.Close()
	file, err := root.Open(asset.relativePath())
	if err != nil {
		return nil, nil, err
	}
	info, err := file.Stat()
	if err != nil || !asset.matchesFile(info) || info.Size() > 128<<20 {
		file.Close()
		return nil, nil, errors.New("invalid image asset file")
	}
	config, err := imageDecodeConfig(io.LimitReader(file, imageUploadLimit), asset.MIMEType)
	if err != nil || config.Width < 1 || config.Height < 1 || int64(config.Width)*int64(config.Height) > 64<<20 ||
		(asset.Width > 0 && asset.Width != config.Width) || (asset.Height > 0 && asset.Height != config.Height) {
		file.Close()
		return nil, nil, errors.New("invalid image asset contents")
	}
	_, err = file.Seek(0, io.SeekStart)
	if err != nil {
		file.Close()
		return nil, nil, err
	}
	return file, info, nil
}

func imageBatchOutputName(filename string) bool {
	if !strings.HasPrefix(filename, "image-") || !strings.HasSuffix(filename, ".png") {
		return false
	}
	index := strings.TrimSuffix(strings.TrimPrefix(filename, "image-"), ".png")
	value, err := strconv.Atoi(index)
	return err == nil && value >= 2 && value <= 8 && strconv.Itoa(value) == index
}

func (s *Server) imageUploadHandler(c *gin.Context) {
	requestID, sessionID := c.Query("request_id"), c.Query("session_id")
	videoFrame := c.Query("video_frame") == "true"
	if videoFrame && (requestID == "" || sessionID != "") {
		c.JSON(http.StatusBadRequest, gin.H{"error": "video frames require an upload request_id and no chat session"})
		return
	}
	if requestID != "" && !imageSafeID(requestID) || len(sessionID) > 256 || !utf8.ValidString(sessionID) || strings.ContainsAny(sessionID, "\x00\r\n") || len(c.Request.URL.Query()["request_id"]) > 1 || len(c.Request.URL.Query()["session_id"]) > 1 {
		c.JSON(400, gin.H{"error": "invalid image upload request_id or session_id"})
		return
	}
	kind, _, err := mime.ParseMediaType(c.GetHeader("Content-Type"))
	extension := ""
	switch kind {
	case "image/png":
		extension = ".png"
	case "image/jpeg":
		extension = ".jpg"
	case "image/webp":
		extension = ".webp"
	}
	if err != nil || extension == "" {
		c.JSON(415, gin.H{"error": "upload a PNG, JPEG or WebP image with its image Content-Type"})
		return
	}
	if c.Request.ContentLength > imageUploadLimit {
		c.JSON(413, gin.H{"error": "reference images are limited to 48 MiB"})
		return
	}
	ctx := c.Request.Context()
	if err := ctx.Err(); err != nil {
		imageUploadReadError(c, err)
		return
	}
	v := s.imageService()
	v.mu.Lock()
	if v.closed {
		v.mu.Unlock()
		c.JSON(http.StatusConflict, gin.H{"error": "WildLlama is shutting down"})
		return
	}
	parent := v.ctx
	v.imageUploads++
	v.workers.Add(1)
	v.mu.Unlock()
	defer func() {
		v.mu.Lock()
		v.imageUploads--
		v.mu.Unlock()
		v.workers.Done()
	}()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(parent, cancel)
	defer stop()
	defer guardRequestUpload(ctx, http.NewResponseController(c.Writer), c.Request.Body)()

	// Full decoder validation is serialized. The 64-megapixel bound is checked
	// before allocating pixels; concurrent uploads cannot multiply that cost.
	select {
	case v.uploadSlot <- struct{}{}:
		defer func() { <-v.uploadSlot }()
	case <-ctx.Done():
		imageUploadReadError(c, ctx.Err())
		return
	}
	if err := ctx.Err(); err != nil {
		imageUploadReadError(c, err)
		return
	}
	v.mu.Lock()
	if err := v.checkImageSessionLocked(sessionID, requestID); err != nil {
		v.mu.Unlock()
		c.JSON(410, gin.H{"error": err.Error()})
		return
	}
	outputRoot := v.config.OutputDir
	reserveDisk := v.config.MinFreeDiskMiB
	existing, repeated := v.imageUploadByRequestIDLocked(requestID)
	v.mu.Unlock()
	if repeated {
		if existing.SessionID != sessionID {
			c.JSON(409, gin.H{"error": "image upload request_id belongs to a different session"})
			return
		}
		// Video frames and image references have different retention rules.
		if existing.VideoFrame != videoFrame {
			c.JSON(409, gin.H{"error": "image upload request_id belongs to a different asset role"})
			return
		}
		fingerprint, err := imageReadUpload(ctx, c, io.Discard, sessionID, kind)
		if err != nil {
			imageUploadReadError(c, err)
			return
		}
		if existing.UploadFingerprint != fingerprint {
			c.JSON(409, gin.H{"error": "image upload request_id belongs to different image bytes or media type"})
			return
		}
		if err := imageVerifyUploadedAsset(ctx, existing); err != nil {
			if ctx.Err() != nil {
				imageUploadReadError(c, ctx.Err())
				return
			}
			c.JSON(410, gin.H{"error": "the original uploaded image is unavailable or changed; submit a new request_id"})
			return
		}
		// A slow retry can overlap a deletion while hashing the body and file.
		v.mu.Lock()
		current, live := v.liveImageAssetLocked(existing.AssetID)
		currentErr := v.checkImageSessionLocked(sessionID, requestID)
		v.mu.Unlock()
		if currentErr != nil || !live || current.RequestID != requestID || current.UploadFingerprint != fingerprint {
			c.JSON(http.StatusGone, gin.H{"error": "the original uploaded image is no longer available"})
			return
		}
		c.JSON(http.StatusOK, gin.H{"asset": current.imageAsset, "replayed": true})
		return
	}
	id := "input-" + newImageID()
	filename := "image" + extension
	directory := filepath.Join(outputRoot, "inputs", id)
	budgetCtx := imagegen.WithDiskReserve(ctx, reserveDisk)
	needed := c.Request.ContentLength
	if needed < 0 {
		needed = imageUploadLimit
	}
	if err := imagegen.CheckDiskSpace(budgetCtx, directory, needed); err != nil {
		c.JSON(507, gin.H{"error": err.Error()})
		return
	}
	if err = imageWriteAllowed(directory); err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	if err = os.MkdirAll(directory, 0700); err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	defer os.Remove(directory) // only removes this newly created directory if empty
	file, err := os.CreateTemp(directory, ".upload-*.tmp")
	if err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	temporary := file.Name()
	defer os.Remove(temporary)
	content := sha256.New()
	fingerprint, err := imageReadUpload(ctx, c, io.MultiWriter(file, content), sessionID, kind)
	if err == nil {
		err = ctx.Err()
	}
	if err == nil {
		err = file.Sync()
	}
	closeErr := file.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		imageUploadReadError(c, err)
		return
	}
	input, err := os.Open(temporary)
	if err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	config, err := imageDecodeConfig(io.LimitReader(imageRequestReader{ctx, input}, imageUploadLimit), kind)
	if ctx.Err() != nil {
		input.Close()
		imageUploadReadError(c, ctx.Err())
		return
	}
	if err != nil || config.Width <= 0 || config.Height <= 0 || int64(config.Width)*int64(config.Height) > 64<<20 {
		input.Close()
		c.JSON(400, gin.H{"error": "invalid reference image or dimensions above 64 megapixels"})
		return
	}
	if _, err = input.Seek(0, io.SeekStart); err == nil {
		var decoded image.Image
		decoded, err = imageDecode(io.LimitReader(imageRequestReader{ctx, input}, imageUploadLimit), kind)
		if err == nil && (decoded.Bounds().Dx() != config.Width || decoded.Bounds().Dy() != config.Height) {
			err = errors.New("image dimensions changed while decoding")
		}
	}
	info, statErr := input.Stat()
	input.Close()
	if ctx.Err() != nil {
		imageUploadReadError(c, ctx.Err())
		return
	}
	if err != nil {
		c.JSON(400, gin.H{"error": "reference image data is incomplete or invalid"})
		return
	}
	if statErr != nil {
		c.JSON(500, gin.H{"error": statErr.Error()})
		return
	}
	path := filepath.Join(directory, filename)
	if err = os.Rename(temporary, path); err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	asset := imageAssetRecord{imageAsset: imageAsset{AssetID: id + "/" + filename, RequestID: requestID, SessionID: sessionID, JobID: id, Filename: filename, MIMEType: kind, Path: path, Width: config.Width, Height: config.Height}, OutputRoot: outputRoot, Input: true}
	asset.Bytes, asset.ModifiedNS = info.Size(), info.ModTime().UnixNano()
	asset.ContentSHA256 = hex.EncodeToString(content.Sum(nil))
	if sessionID == "" && requestID == "" {
		asset.GeneratedAtMS = time.Now().UnixMilli()
		name := c.Query("name")
		if len(name) <= 255 && !strings.ContainsAny(name, "/\\\x00\r\n") {
			asset.ReferenceName = name
		}
	}
	if requestID != "" {
		asset.UploadFingerprint = fingerprint
	}
	if videoFrame {
		asset.VideoFrame = true
		asset.GeneratedAtMS = time.Now().UnixMilli()
	}
	v.mu.Lock()
	if err := ctx.Err(); err != nil || parent.Err() != nil {
		v.mu.Unlock()
		_ = os.Remove(path)
		imageUploadReadError(c, context.Canceled)
		return
	}
	if err := v.checkImageSessionLocked(sessionID, requestID); err != nil {
		v.mu.Unlock()
		_ = os.Remove(path)
		c.JSON(410, gin.H{"error": err.Error()})
		return
	}
	v.assets[asset.AssetID] = asset
	err = v.persistImageAssetsLocked(map[string]imageAssetRecord{asset.AssetID: asset}, nil)
	if err != nil {
		delete(v.assets, asset.AssetID)
	}
	v.mu.Unlock()
	if err != nil {
		_ = os.Remove(path)
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusCreated, gin.H{"asset": asset.imageAsset})
}

func (v *imageService) imageUploadByRequestIDLocked(id string) (imageAssetRecord, bool) {
	if id != "" {
		for _, asset := range v.assets {
			if asset.Input && asset.RequestID == id {
				return asset, true
			}
		}
	}
	return imageAssetRecord{}, false
}

func imageUploadHash(sessionID, kind string) hash.Hash {
	digest := sha256.New()
	digest.Write([]byte("wildllama-image-upload-v1\x00"))
	for _, value := range []string{sessionID, kind} {
		var size [8]byte
		binary.LittleEndian.PutUint64(size[:], uint64(len(value)))
		digest.Write(size[:])
		digest.Write([]byte(value))
	}
	return digest
}

func imageReadUpload(ctx context.Context, c *gin.Context, target io.Writer, sessionID, kind string) (string, error) {
	digest := imageUploadHash(sessionID, kind)
	body := http.MaxBytesReader(c.Writer, c.Request.Body, imageUploadLimit)
	controller := http.NewResponseController(c.Writer)
	src := &uploadReader{ctx: ctx, controller: controller, body: body, remaining: c.Request.ContentLength}
	if _, err := io.Copy(io.MultiWriter(target, digest), src); err != nil {
		return "", err
	}
	return hex.EncodeToString(digest.Sum(nil)), nil
}

func imageVerifyUploadedAsset(ctx context.Context, asset imageAssetRecord) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	file, err := openImageAsset(asset)
	if err != nil {
		return err
	}
	defer file.Close()
	digest := imageUploadHash(asset.SessionID, asset.MIMEType)
	if _, err := io.Copy(digest, io.LimitReader(imageRequestReader{ctx, file}, imageUploadLimit+1)); err != nil {
		return err
	}
	if hex.EncodeToString(digest.Sum(nil)) != asset.UploadFingerprint {
		return errors.New("uploaded image changed")
	}
	return nil
}

func imageUploadReadError(c *gin.Context, err error) {
	var max *http.MaxBytesError
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		c.JSON(499, gin.H{"error": err.Error()})
	} else if errors.As(err, &max) {
		c.JSON(413, gin.H{"error": "reference images are limited to 48 MiB"})
	} else {
		c.JSON(400, gin.H{"error": err.Error()})
	}
}
