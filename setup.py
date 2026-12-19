"""Build the fastgn PyTorch extension in place:

    python setup.py build_ext --inplace

This compiles csrc/*.cu and csrc/*.cpp into fastgn/_C*.so. Ninja is not
required (the plain setuptools builder is used). The target GPU architecture
comes from TORCH_CUDA_ARCH_LIST, or the GPU in this machine if that is unset.
"""
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = os.path.dirname(os.path.abspath(__file__))

setup(
    name='fastgn',
    version='1.0.0',
    description='Fast GroupNorm forward for small-batch inference (EE 5351 final project)',
    packages=['fastgn'],
    ext_modules=[
        CUDAExtension(
            name='fastgn._C',
            sources=['csrc/binding.cpp', 'csrc/groupnorm_kernels.cu', 'csrc/groupnorm_cpu.cpp'],
            include_dirs=[os.path.join(HERE, 'csrc')],
            extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3', '-lineinfo']},
        )
    ],
    cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
)
