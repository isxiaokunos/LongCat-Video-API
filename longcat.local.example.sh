# Copy to longcat.local.sh; the local file is ignored by Git.
export LONGCAT_GPU=0
export LONGCAT_PORT=11536
export LONGCAT_HOST=127.0.0.1
export LONGCAT_ATTENTION_BACKEND=fa2
export LONGCAT_EXECUTION_MODE=resident
export LONGCAT_RESIDENT_USE_DISTILL=true
export LONGCAT_RESIDENT_USE_FP8=false
export LONGCAT_RESIDENT_USE_INT8=false
export LONGCAT_RESIDENT_COMPILE_DIT=false
export LONGCAT_RESIDENT_COMPILE_VAE=false
# Optional: explicit environment, project or CUDA toolkit paths.
# export LONGCAT_VENV=/path/to/venv
# export LONGCAT_PROJECT_DIR=/path/to/LongCat-Video-API
# export LONGCAT_DATA_DIR=/path/to/data
# export CUDA_HOME=/usr/local/cuda
# export PATH="$CUDA_HOME/bin:$PATH"
