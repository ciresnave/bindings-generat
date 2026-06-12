typedef void* CudaHandle;
typedef struct Node Node;

// Test 1: Two-level pointer *const *mut (like cudaMemcpyBatchAsync dsts)
void testFunc1(const void** dsts);

// Test 2: Two-level pointer *mut *const (like cudaStreamGetCaptureInfo dependencies_out)  
void testFunc2(Node* const* dependencies_out);

// Test 3: Single-level const pointer
typedef struct Params Params;
void testFunc3(const Params* paramsarray);
