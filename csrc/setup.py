from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="spark_sm121_ops",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="spark_sm121_ops._C",
            sources=["spark_sm121_ops.cu", "spark_sm121_bounded_radix_topk.cu"],
            include_dirs=[".", "/workspace/vllm/csrc/attention/dsa/topk", "/workspace/vllm/csrc"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math", "-gencode", "arch=compute_120,code=sm_120", "-gencode", "arch=compute_121,code=sm_121"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
