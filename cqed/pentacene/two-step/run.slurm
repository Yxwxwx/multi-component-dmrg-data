#!/bin/bash
#SBATCH --job-name pCQED
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=cpu
#SBATCH --mem=500G
#SBATCH --no-requeue


TMPDIR=/nvme/$USER/pcqed
if [ -d $TMPDIR ]; then
    rm -rf $TMPDIR
fi
mkdir -p $TMPDIR

# pyscf
export PYSCF_TMPDIR=$TMPDIR
export PYSCF_MAX_MEMORY=500000 # 500GB


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u pCQED-DMRG.py > pCQED-DMRG.out

mkdir -p "${PWD}/tmp"
tar cf - -C "$TMPDIR" . | tar xf - -C "${PWD}/tmp"
rm -rf "$TMPDIR"