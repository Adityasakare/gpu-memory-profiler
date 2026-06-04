#include <cupti.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "RingBuffer.hpp"


#define CUPTI_CHECK(call)                                        \
  do {                                                           \
    CUptiResult _e = (call);                                     \
    if (_e != CUPTI_SUCCESS) {                                   \
      const char* msg;                                           \
      cuptiGetResultString(_e, &msg);                            \
      fprintf(stderr, "CUPTI error at %s:%d - %s\n",            \
              __FILE__, __LINE__, msg);                          \
      exit(EXIT_FAILURE);                                        \
    }                                                            \
  } while(0)

#define CUDA_CHECK(call)                                         \
  do {                                                           \
    cudaError_t _e = (call);                                     \
    if (_e != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error: %s\n",                       \
              cudaGetErrorString(_e));                           \
      exit(EXIT_FAILURE);                                        \
    }                                                            \
  } while(0)


static CuptiRingBuffer g_ring;

void CUPTIAPI bufferRequested(uint8_t **buffer,
                               size_t  *size,
                               size_t  *maxNumRecords)
{
  *buffer = g_ring.aquire_slot(size);
  *maxNumRecords = 0;
}

void CUPTIAPI bufferCompleted(CUcontext    ctx,
                               uint32_t     streamId,
                               uint8_t     *buffer,
                               size_t       size,
                               size_t       validSize) 
{
  (void)ctx; (void)streamId; (void)size;
  
  // mark this lsot as ready for reading
  g_ring.release_slot(buffer, validSize);

  // drain all available slots
  while (g_ring.has_data()) 
  {
    
    CuptiRingBuffer::Slots* slot = g_ring.peek_head();
    if(!slot || slot->valid_size == 0)
	    break;
    // walk very record inside this slots
    CUpti_Activity *record = NULL;
    while(true){

    CUptiResult status = cuptiActivityGetNextRecord(
        buffer, validSize, &record);

    if (status == CUPTI_SUCCESS) 
    {
      if (record->kind == CUPTI_ACTIVITY_KIND_KERNEL) 
      {
        CUpti_ActivityKernel9 *k = (CUpti_ActivityKernel9*)record;
        uint64_t duration_ns = k->end - k->start;
        printf("KERNEL  %-50s  %6llu us  grid(%d,%d,%d)\n",
               k->name,
               (unsigned long long)duration_ns / 1000,
               k->gridX, k->gridY, k->gridZ);

      } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) 
      {
        CUpti_ActivityMemcpy5 *m = (CUpti_ActivityMemcpy5*)record;
        printf("MEMCPY  %llu bytes  %llu us\n",
               (unsigned long long)m->bytes,
               (unsigned long long)(m->end - m->start) / 1000);
      }

    } else if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) 
    {
      break;
    } else {
      const char* msg;
      cuptiGetResultString(status, &msg);
      fprintf(stderr, "GetNextRecord: %s\n", msg);
      break;
    }
  }

  g_ring.consume_head();
  }
}

// CUDA kernel to profile
__global__ void vectorAdd(const float* A, const float* B,
                          float* C, int N) 
{
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < N) C[i] = A[i] + B[i];
}

int main() 
{
  printf("=== gpuprofiler : CUPTI hello world with Ring Buffer ===\n\n");
  printf("Ring buffer: %zu slots X %zu MB = %zu MB total upfront\n\n",
		  CuptiRingBuffer::num_slots(),
		  CuptiRingBuffer::slot_size() / (1024 * 1024),
		  CuptiRingBuffer::num_slots() * 
		  CuptiRingBuffer::slot_size() / (1024 * 1024));

  // Register callbacks BEFORE any CUDA call
  CUPTI_CHECK(cuptiActivityRegisterCallbacks(
      bufferRequested, bufferCompleted));

  CUPTI_CHECK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL));
  CUPTI_CHECK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));


  const int N = 1 << 20;
  size_t bytes = N * sizeof(float);

  float *h_A = (float*)malloc(bytes);
  float *h_B = (float*)malloc(bytes);
  float *h_C = (float*)malloc(bytes);
  for (int i = 0; i < N; i++) 
  { 
	  h_A[i] = 1.0f; h_B[i] = 2.0f; 
  }

  float *d_A, *d_B, *d_C;
  CUDA_CHECK(cudaMalloc(&d_A, bytes));
  CUDA_CHECK(cudaMalloc(&d_B, bytes));
  CUDA_CHECK(cudaMalloc(&d_C, bytes));

  CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

  int threadsPerBlock = 256;
  int blocksPerGrid   = (N + threadsPerBlock - 1) / threadsPerBlock;
  vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

  CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());

  // flush any remaining CUPTI buffers
  CUPTI_CHECK(cuptiActivityFlushAll(0));

  cuptiActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL);
  cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY);

  cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
  free(h_A); free(h_B); free(h_C);
	
  printf("\nDone. Ring slots currently in use: %zu / %zu\n",
		  g_ring.size(), CuptiRingBuffer::num_slots());
  return 0;
}
