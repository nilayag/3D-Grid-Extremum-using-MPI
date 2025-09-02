# CS633 Assignment – Group 34  

## Overview  
This project implements a parallel MPI algorithm to compute local minima and maxima over a 3D grid across multiple time steps. The grid is partitioned across processes, which exchange boundary data and aggregate results efficiently.  

## Key Features  
- 3D indexing macro for efficient array access  
- Balanced data distribution with `MPI_Scatterv`  
- Custom MPI datatypes for boundary face communication  
- Non-blocking neighbor communication for overlap of computation and communication  
- Global extrema aggregation using `MPI_Reduce`  
- Timing measurements for read, compute, and total execution phases  

## Results Summary  
- Computation scales effectively up to 32 processes  
- Overhead from communication dominates at higher process counts  
- Read time increases with more processes due to distribution overhead  

## Contributors  
- **Aarsh Walavalkar (220013)** – Code base, measurement logic, report  
- **Bhaumik Chawda (220292)** – MPI datatypes, debugging, report  
- **Nilay Agarwal (220714)** – MPI datatypes, debugging, report  
- **Tanush Goel (221131)** – Data distribution optimizations, report  
