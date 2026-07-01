#!/bin/bash
#SBATCH --job-name HCN_EXCITED_SZ
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu
#SBATCH --mem=200G
#SBATCH --no-requeue


TMPDIR=/nvme/$USER/$SLURM_JOB_NAME/
if [ -d $TMPDIR ]; then
    rm -rf $TMPDIR
fi
mkdir -p $TMPDIR

# pyscf
export PYSCF_TMPDIR=$TMPDIR
export PYSCF_MAX_MEMORY=200000 # 100GB


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u dmrg.py > dmrg.out

mkdir -p "${PWD}/tmp"
tar cf - -C "$TMPDIR" . | tar xf - -C "${PWD}/tmp"
rm -rf "$TMPDIR"