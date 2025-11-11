# Assignment Report 2: Monte Carlo estimation of the volume of an n-dimension l^p

This repository contains PDF file with report and .cpp and .ipynb scripts that were used to run the calculations. 

- **`src/`**  
  Scripts used to implement the methods.   
  - `part_A.cpp` 
  - `part_B.cpp`  
  - `part_C_1.cpp` 
  - `part_C_2.cpp`
  - `part_C_3.cpp`
  - `part_C_4.cpp` 
  - `part_B_plot.ipynb` 
  - `part_C_1_plot.ipynb` 
  - `part_C_2_plot.ipynb` 
  - `part_C_3_plot.ipynb` 
  - `part_C_4_plot.ipynb` 
- **`report/`**
  - `report_a1_moldazhanov.pdf`

## Install libraries
```bash
# Update package manager
sudo apt update

# Install G++ compiler
sudo apt install -y build-essential

# Install Python and pip
sudo apt install -y python3 python3-pip

```
## Build & Run
```bash
# Part A
g++ -O3 -fopenmp part_A.cpp -o part_A && ./part_A n p R N [optional seed]

# Part B
export OMP_NUM_THREADS=16
g++ -O3 -fopenmp part_B.cpp -o part_B && ./part_B n p R N [optional seed]

# Part C_1
g++ -O3 -fopenmp part_C_1.cpp -o part_C_1 && ./part_C_1 

# Part C_2
g++ -O3 -fopenmp part_C_2.cpp -o part_C_2 && ./part_C_2

# Part C_3
g++ -O3 -fopenmp part_C_3.cpp -o part_C_3 && ./part_C_3

# Part C_4
g++ -O3 -fopenmp part_C_4.cpp -o part_C_4 && ./part_C_4 n p R N [optional seed]


```
## Author
Aldiyar Moldazhanov
last updated: 2025-09-06
