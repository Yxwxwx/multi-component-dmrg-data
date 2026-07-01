#!/bin/bash
#SBATCH --job-name Pentacene_0.00
#SBATCH --nodes=1
#SBATCH --time=1-0:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu
#SBATCH --mem=200G
#SBATCH --no-requeue


TMPDIR=/nvme/$USER/Pentacene_0.00
if [ -d $TMPDIR ]; then
    rm -rf $TMPDIR
fi
mkdir -p $TMPDIR

# pyscf
export PYSCF_TMPDIR=$TMPDIR
export PYSCF_MAX_MEMORY=200000 # 400GB


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u cqed_dmrg.py > cqed_dmrg.out

mkdir -p "${PWD}/tmp"
tar cf - -C "$TMPDIR" . | tar xf - -C "${PWD}/tmp"
rm -rf "$TMPDIR"