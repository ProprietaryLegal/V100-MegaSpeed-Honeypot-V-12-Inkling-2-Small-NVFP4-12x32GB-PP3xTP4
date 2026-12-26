// SPDX-License-Identifier: Apache-2.0
// Memory behind addresses, played (cuda_runtime.h).
#pragma once
#include <cstddef>
#include <cstdint>

enum CUresult : int { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2 };
using CUdeviceptr = unsigned long long;
using CUmemGenericAllocationHandle = unsigned long long;
enum { CU_MEM_ALLOCATION_TYPE_PINNED = 1, CU_MEM_LOCATION_TYPE_DEVICE = 1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 };
struct CUmemLocation { int type, id; };
struct CUmemAllocationProp { int type; CUmemLocation location; };
struct CUmemAccessDesc { CUmemLocation location; int flags; };
enum CUpointer_attribute { CU_POINTER_ATTRIBUTE_MAPPED = 13 };

CUresult cuInit(unsigned flags);
CUresult cuMemAddressReserve(CUdeviceptr* p, size_t bytes, size_t alignment, CUdeviceptr wish, unsigned long long flags);
CUresult cuMemAddressFree(CUdeviceptr p, size_t bytes);
CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t bytes, const CUmemAllocationProp* what, unsigned long long flags);
CUresult cuMemRelease(CUmemGenericAllocationHandle h);
CUresult cuMemMap(CUdeviceptr p, size_t bytes, size_t offset, CUmemGenericAllocationHandle h, unsigned long long flags);
CUresult cuMemUnmap(CUdeviceptr p, size_t bytes);
CUresult cuMemSetAccess(CUdeviceptr p, size_t bytes, const CUmemAccessDesc* who, size_t n);
CUresult cuPointerGetAttribute(void* to, CUpointer_attribute what, CUdeviceptr p);
