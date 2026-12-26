# SPDX-License-Identifier: Apache-2.0
# Common flags of the Volta build.
NVCC_FLAGS = ('-std=c++17', '-O3', '-gencode', 'arch=compute_70,code=sm_70', '--diag-error=940', '-Xcompiler=-Werror=return-type,-fPIC,-fvisibility=default', '-Xptxas=-v', '-lineinfo', '-shared')
