package main

/*
#cgo CFLAGS: -I${SRCDIR}/core
#cgo LDFLAGS: -L${SRCDIR}/core -limagecore -lturbojpeg
#include "imagelib.h"
*/
import "C"

import (
	"errors"
	"io"
	"net/http"
	"runtime"
	"strconv"
	"sync"
	"unsafe"

	"github.com/gin-gonic/gin"
)

type job struct {
	input       []byte
	inputRef    *[]byte
	hasPool     bool
	quality     int
	targetWidth int
	resp        chan result
}

type result struct {
	outPtr  *C.uchar
	outSize C.size_t
	err     error
}

var (
	jobCh   chan job
	bufPool sync.Pool
)

func main() {
	bufPool = sync.Pool{
		New: func() interface{} {
			b := make([]byte, 0, 4<<20)
			return &b
		},
	}

	workers := runtime.NumCPU()
	if workers < 2 {
		workers = 2
	}
	jobCh = make(chan job, workers*2)
	for i := 0; i < workers; i++ {
		go worker()
	}

	r := gin.Default()
	r.POST("/v1/optimize", handleOptimize)

	r.Run(":8080")
}

func handleOptimize(c *gin.Context) {
	file, header, err := c.Request.FormFile("file")
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "missing file"})
		return
	}
	defer file.Close()

	quality := parseInt(c.Query("quality"), 85)
	width := parseInt(c.Query("width"), 0)

	var (
		buf     []byte
		bufRef  *[]byte
		hasPool bool
	)

	if header != nil && header.Size > 0 {
		buf, bufRef = getBuffer(header.Size)
		hasPool = true
		n, err := io.ReadFull(file, buf)
		if err != nil {
			if errors.Is(err, io.ErrUnexpectedEOF) {
				buf = buf[:n]
			} else {
				if hasPool {
					bufPool.Put(bufRef)
				}
				c.JSON(http.StatusBadRequest, gin.H{"error": "failed to read file"})
				return
			}
		}
	} else {
		data, err := io.ReadAll(file)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "failed to read file"})
			return
		}
		buf = data
	}

	if len(buf) == 0 {
		if hasPool {
			bufPool.Put(bufRef)
		}
		c.JSON(http.StatusBadRequest, gin.H{"error": "empty file"})
		return
	}

	respCh := make(chan result, 1)
	jobCh <- job{
		input:       buf,
		inputRef:    bufRef,
		hasPool:     hasPool,
		quality:     quality,
		targetWidth: width,
		resp:        respCh,
	}
	res := <-respCh

	if hasPool {
		bufPool.Put(bufRef)
	}

	if res.err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": res.err.Error()})
		return
	}

	outLen := int(res.outSize)
	if outLen <= 0 {
		C.free_buffer(res.outPtr)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "invalid output"})
		return
	}
	outSlice := unsafe.Slice((*byte)(unsafe.Pointer(res.outPtr)), outLen)
	c.Data(http.StatusOK, "image/jpeg", outSlice)
	C.free_buffer(res.outPtr)
}

func worker() {
	for j := range jobCh {
		res := result{}

		inPtr := (*C.uchar)(unsafe.Pointer(&j.input[0]))
		var outPtr *C.uchar
		var outSize C.size_t

		ret := C.optimize_jpeg(inPtr, C.size_t(len(j.input)), &outPtr, &outSize, C.int(j.quality), C.int(j.targetWidth))
		runtime.KeepAlive(j.input)
		if ret != 0 {
			errMsg := C.GoString(C.last_error())
			if errMsg == "" {
				errMsg = "optimize_jpeg failed"
			}
			res.err = errors.New(errMsg)
		} else {
			res.outPtr = outPtr
			res.outSize = outSize
		}

		j.resp <- res
	}
}

func getBuffer(size int64) ([]byte, *[]byte) {
	bufRef := bufPool.Get().(*[]byte)
	if int64(cap(*bufRef)) < size {
		*bufRef = make([]byte, size)
	}
	buf := (*bufRef)[:size]
	return buf, bufRef
}

func parseInt(value string, def int) int {
	if value == "" {
		return def
	}
	v, err := strconv.Atoi(value)
	if err != nil {
		return def
	}
	return v
}