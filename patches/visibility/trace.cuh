#include <cuda_runtime.h>
struct UavTrace {int *mask, *count; float *z,*mass; int *ids; int cap;};
static __device__ UavTrace storage;
extern "C" int select_pixels(int *mask,int *count,float *z,float *mass,int *ids,int cap){
    UavTrace arg={mask,count,z,mass,ids,cap};
    return (int)cudaMemcpyToSymbol(storage, &arg, sizeof(arg));
}
__device__ __forceinline__ void save_layer(unsigned int pix,int id,float z,float w){
    if(storage.mask==nullptr) return;
    int slot=storage.mask[pix]-1;
    if(slot<0) return;
    int n=atomicAdd(&storage.count[slot],1);
    if(n>=storage.cap)return;
    int idx=slot*storage.cap+n;
    storage.z[idx]=z; storage.mass[idx]=w; storage.ids[idx]=id;
}
