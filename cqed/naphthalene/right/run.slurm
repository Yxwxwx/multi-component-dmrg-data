#!/bin/bash
#SBATCH --job-name=nap_right
#SBATCH --nodes=1
#SBATCH --time=1-0:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=cpu
#SBATCH --mem=200G
#SBATCH --no-requeue
#SBATCH --export=NONE

set -euo pipefail

echo "===== job starts ====="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "SLURM_NODELIST=$SLURM_NODELIST"
echo "SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK"

module purge
module load anaconda3-2024.10-1 openmpi-5.0.6/gcc-13.3.0
conda activate pyscf_311

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
unset ftp_proxy FTP_PROXY
export NO_PROXY="*"

TMPDIR=/nvme/$USER/$SLURM_JOB_NAME
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR"

export TMPDIR=$TMPDIR
export PYSCF_TMPDIR=$TMPDIR
export PYSCF_MAX_MEMORY=200000

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1


/usr/bin/time -v python -u cqed_dmrg.py > cqed_dmrg.out

echo "===== after python ====="
date

echo "===== tmpdir size ====="
du -sh "$TMPDIR" || true

rm -rf "$TMPDIR"

echo "===== job ends ====="
date
