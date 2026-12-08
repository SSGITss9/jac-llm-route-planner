# Third-party notices

This package (`routes/tsp/`) contains algorithms and instances adapted from or referencing
open-source educational and academic sources:

1. **Optimization Algorithms: AI techniques for design, planning, and control problems**
   - Author: Alaa Khamis (Manning Publications, 2024)
   - Code repository: https://github.com/Optimization-Algorithms-Book/Code-Listings
   - Code adapted:
     - Permutation Genetic Algorithm (`solve_genetic`) based on the Chapter 8 `GA_Lab_Companion.ipynb` (OX1 order crossover, inversion mutation, and $(\mu + \lambda)$ survivor selection).
     - Ant Colony System (`solve_ant_colony`) based on `Chapter 8/Projects/Bus_routing/ACS_TSP.py` ($q_0$ pseudo-random proportional rule, local and global pheromone updates, adapted for asymmetric cost matrices on NumPy arrays).
     - QES School Bus instance data (`Final_School_Bus_Stops_QES.csv` and `Trip_matrix.csv`) from Chapter 8 Bus Routing project.
     - 20-city US tour instance coordinates and optimum (10,934.8 km) from Chapter 8 GA Lab.
   - License: MIT License
     ```
     MIT License

     Copyright (c) 2024 Alaa Khamis. Optimization Algorithms: AI techniques for design, planning, and control problems. Manning Publications, 2024.

     Permission is hereby granted, free of charge, to any person obtaining a copy
     of this software and associated documentation files (the "Software"), to deal
     in the Software without restriction, including without limitation the rights
     to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
     copies of the Software, and to permit persons to whom the Software is
     furnished to do so, subject to the following conditions:

     The above copyright notice and this permission notice shall be included in all
     copies or substantial portions of the Software.

     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
     IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
     FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
     AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
     LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
     OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
     ```

2. **TSPLIB and jorlib test instances**
   - `berlin52.tsp` (Groetschel, 52 locations in Berlin, TSPLIB EUC_2D optimum 7542).
   - `eilA101.vrp` (Eilon, Watson-Gandy, Christofides 1971, CVRP 101 customers, capacity 200).
   - Hosted by COIN-OR jorlib: https://github.com/coin-or/jorlib (EPL / CPL licenses).
