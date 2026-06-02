#include <cupti.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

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

static const size_t BUF_SIZE  = 2 * 1024 * 1024;
static const size_t ALIGN_VAL = 8;

void CUPTIAPI bufferRequested(uint8_t **buffer,
                               size_t  *size,
                               size_t  *maxNumRecords)
{
  uint8_t *rawBuf = (uint8_t*)malloc(BUF_SIZE + ALIGN_VAL);
  if (!rawBuf) 
  { 
	  fprintf(stderr, "OOM\n"); 
	  exit(1); 
  }
  *buffer = (uint8_t*)(((uintptr_t)rawBuf + ALIGN_VAL - 1)
                        & ~(ALIGN_VAL - 1));
  *size   = BUF_SIZE;
  *maxNumRecords = 0;
}

void CUPTIAPI bufferCompleted(CUcontext    ctx,
                               uint32_t     streamId,
                               uint8_t     *buffer,
                               size_t       size,
                               size_t       validSize) 
{
  (void)ctx; (void)streamId; (void)size;
  CUpti_Activity *record = NULL;

  while (true) 
  {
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

  free(buffer);
}

__global__ void vectorAdd(const float* A, const float* B,
                          float* C, int N) 
{
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < N) C[i] = A[i] + B[i];
}

int main() 
{
  printf("=== gpuprofiler : CUPTI hello world ===\n\n");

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

  CUPTI_CHECK(cuptiActivityFlushAll(0));

  cuptiActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL);
  cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY);

  cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
  free(h_A); free(h_B); free(h_C);

  printf("\nDone. If you saw KERNEL/MEMCPY lines above, CUPTI works!\n");
  return 0;
}
