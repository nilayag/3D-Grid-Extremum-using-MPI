 #include <stdio.h>
 #include <stdlib.h>
 #include <string.h>
 #include <mpi.h>
 #include <float.h>
 #include <assert.h>
 
 #define NDIMS 3
 
 /* Macro to compute the linear index into a 3D array stored in C order.
    Full array dimensions: (nz_total, ny_total, nx_total). */
 #define IDX(k, j, i, ny_total, nx_total) (((k) * (ny_total) + (j)) * (nx_total) + (i))

 int get_neighbor_rank(int rank, int rx, int ry, int rz,
                       int dx, int dy, int dz,
                       int PX, int PY, int PZ)
 {
     int nx = rx + dx, ny = ry + dy, nz = rz + dz;
     if (nx < 0 || nx >= PX || ny < 0 || ny >= PY || nz < 0 || nz >= PZ)
         return MPI_PROC_NULL;
     return nz * (PX * PY) + ny * PX + nx;
 }
 
 int main(int argc, char *argv[])
 {
     int rank, nprocs;
     MPI_Init(&argc, &argv);
     double start_time, read_end, calc_end;
     start_time = MPI_Wtime();
     
     MPI_Comm_rank(MPI_COMM_WORLD, &rank);
     MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
     
     if (argc != 10) {
         if (rank == 0)
             fprintf(stderr, "Usage: %s dataset.txt PX PY PZ NX NY NZ NC output.txt\n", argv[0]);
         MPI_Abort(MPI_COMM_WORLD, 1);
     }
     
     /* Parse command-line arguments */
     char input_file[256], output_file[256];
     strcpy(input_file, argv[1]);
     int PX = atoi(argv[2]), PY = atoi(argv[3]), PZ = atoi(argv[4]);
     int NX = atoi(argv[5]), NY = atoi(argv[6]), NZ = atoi(argv[7]);
     int NC = atoi(argv[8]);
     strcpy(output_file, argv[9]);
     
     if (PX * PY * PZ != nprocs) {
         if (rank == 0)
             fprintf(stderr, "Error: PX*PY*PZ must equal total processes (%d)\n", nprocs);
         MPI_Abort(MPI_COMM_WORLD, 1);
     }
     
     /* Compute local domain sizes*/
     int local_nx = NX / PX;
     int local_ny = NY / PY;
     int local_nz = NZ / PZ;
     
     int rx = rank % PX;
     int ry = (rank / PX) % PY;
     int rz = rank / (PX * PY);
     
     // Phase 1: Read dataset on rank 0 and distribute subdomains.
     float *local_data = (float*) malloc(sizeof(float) * local_nx * local_ny * local_nz * NC);
     if (!local_data) {
         fprintf(stderr, "Error: unable to allocate local_data\n");
         MPI_Abort(MPI_COMM_WORLD, 1);
     }
     int scount[nprocs];
     int disp[nprocs];
     disp[0]=0;
     float *buffer = (float*) malloc(sizeof(float) * NX*NY*NZ * NC);
     int count = 0;
     if (rank == 0) {
         int total_points = NX * NY * NZ;
         float *global_data = (float*) malloc(sizeof(float) * total_points * NC);
         if (!global_data) {
             fprintf(stderr, "Error: unable to allocate global_data\n");
             MPI_Abort(MPI_COMM_WORLD, 1);
         }
         FILE *fp = fopen(input_file, "rb");
         if (!fp) {
             fprintf(stderr, "Error: unable to open file %s\n", input_file);
             MPI_Abort(MPI_COMM_WORLD, 1);
         }
         size_t read_count = fread(global_data, sizeof(float), total_points * NC, fp);
         if (read_count != (size_t)(total_points * NC)) {
             fprintf(stderr, "Error: fread read %zu elements (expected %d)\n", read_count, total_points * NC);
             MPI_Abort(MPI_COMM_WORLD, 1);
         }
         fclose(fp);
         
         for (int proc = 0; proc < nprocs; proc++) {
             int prx = proc % PX;
             int pry = (proc / PX) % PY;
             int prz = proc / (PX * PY);
             
             if (!buffer) {
                 fprintf(stderr, "Error: unable to allocate buffer\n");
                 MPI_Abort(MPI_COMM_WORLD, 1);
             }
             
             int x_start = prx * local_nx;
             int y_start = pry * local_ny;
             int z_start = prz * local_nz;
             for (int z = z_start; z < z_start + local_nz; z++) {
                 for (int y = y_start; y < y_start + local_ny; y++) {
                     for (int x = x_start; x < x_start + local_nx; x++) {
                         int global_idx = z * (NY * NX) + y * NX + x;
                         for (int t = 0; t < NC; t++)
                             buffer[count++] = global_data[global_idx * NC + t];
                     }
                 }
             }
            scount[proc]=local_nx*local_ny*local_nz*NC;
            if(proc) disp[proc]=disp[proc-1]+local_nx*local_ny*local_nz*NC;
            
         }
         free(global_data);
     }
     MPI_Scatterv(buffer,scount,disp,MPI_FLOAT,local_data,local_nx*local_ny*local_nz*NC,MPI_FLOAT,0,MPI_COMM_WORLD);
     read_end = MPI_Wtime();
     
     // Phase 2: Build full vol array and copy interior data.
     int full_x = local_nx + 2;
     int full_y = local_ny + 2;
     int full_z = local_nz + 2;
     int full_vol = full_x * full_y * full_z;   // one time-step slice
     float *full_vol_data = (float*) malloc(sizeof(float) * NC * full_vol);
     if (!full_vol_data) {
         fprintf(stderr, "Error: unable to allocate full_vol_data\n");
         MPI_Abort(MPI_COMM_WORLD, 1);
     }
     for (int i = 0; i < NC * full_vol; i++)
         full_vol_data[i] = 0.0f;
     
     /* Copy local_data into the interior of full_vol_data.
        Interior indices: k = 1..local_nz, j = 1..local_ny, i = 1..local_nx.
     */
     for (int t = 0; t < NC; t++) {
         for (int k = 0; k < local_nz; k++) {
             for (int j = 0; j < local_ny; j++) {
                 for (int i = 0; i < local_nx; i++) {
                     int full_vol_idx = IDX(k+1, j+1, i+1, full_y, full_x);
                     full_vol_data[t*full_vol + full_vol_idx] =
                         local_data[((k*local_ny + j)*local_nx + i)*NC + t];
                 }
             }
         }
     }
     free(local_data);
     
     // Phase 3: Prepare data to be sent to neighbours
    
     int count_left = local_nz * local_ny;
     int *blklens_left = (int*) malloc(count_left * sizeof(int));
     int *displs_left = (int*) malloc(count_left * sizeof(int));
     int base_left_send = IDX(1,1,1, full_y, full_x);
     int idx = 0;
     for (int k = 1; k <= local_nz; k++) {
         for (int j = 1; j <= local_ny; j++) {
             int pos = IDX(k, j, 1, full_y, full_x);
             displs_left[idx] = pos - base_left_send;
             blklens_left[idx] = 1;
             idx++;
         }
     }
     MPI_Datatype left_send;
     MPI_Type_indexed(count_left, blklens_left, displs_left, MPI_FLOAT, &left_send);
     MPI_Type_commit(&left_send);
     free(blklens_left); free(displs_left);
     
     int count_left_recv = local_nz * local_ny;
     int *blklens_left_recv = (int*) malloc(count_left_recv * sizeof(int));
     int *displs_left_recv = (int*) malloc(count_left_recv * sizeof(int));
     int base_left_recv = IDX(1,1,0, full_y, full_x);
     idx = 0;
     for (int k = 1; k <= local_nz; k++) {
         for (int j = 1; j <= local_ny; j++) {
             int pos = IDX(k, j, 0, full_y, full_x);
             displs_left_recv[idx] = pos - base_left_recv;
             blklens_left_recv[idx] = 1;
             idx++;
         }
     }
     MPI_Datatype left_recv;
     MPI_Type_indexed(count_left_recv, blklens_left_recv, displs_left_recv, MPI_FLOAT, &left_recv);
     MPI_Type_commit(&left_recv);
     free(blklens_left_recv); free(displs_left_recv);
     
     int count_right = local_nz * local_ny;
     int *blklens_right = (int*) malloc(count_right * sizeof(int));
     int *displs_right = (int*) malloc(count_right * sizeof(int));
     int base_right_send = IDX(1,1,local_nx, full_y, full_x);
     idx = 0;
     for (int k = 1; k <= local_nz; k++) {
         for (int j = 1; j <= local_ny; j++) {
             int pos = IDX(k, j, local_nx, full_y, full_x);
             displs_right[idx] = pos - base_right_send;
             blklens_right[idx] = 1;
             idx++;
         }
     }
     MPI_Datatype right_send;
     MPI_Type_indexed(count_right, blklens_right, displs_right, MPI_FLOAT, &right_send);
     MPI_Type_commit(&right_send);
     free(blklens_right); free(displs_right);
     
     int count_right_recv = local_nz * local_ny;
     int *blklens_right_recv = (int*) malloc(count_right_recv * sizeof(int));
     int *displs_right_recv = (int*) malloc(count_right_recv * sizeof(int));
     int base_right_recv = IDX(1,1,local_nx+1, full_y, full_x);
     idx = 0;
     for (int k = 1; k <= local_nz; k++) {
         for (int j = 1; j <= local_ny; j++) {
             int pos = IDX(k, j, local_nx+1, full_y, full_x);
             displs_right_recv[idx] = pos - base_right_recv;
             blklens_right_recv[idx] = 1;
             idx++;
         }
     }
     MPI_Datatype right_recv;
     MPI_Type_indexed(count_right_recv, blklens_right_recv, displs_right_recv, MPI_FLOAT, &right_recv);
     MPI_Type_commit(&right_recv);
     free(blklens_right_recv); free(displs_right_recv);
     
     /* --- Y-DIRECTION ---  */
     int count_down = local_nz;
     int *blklens_down = (int*) malloc(count_down * sizeof(int));
     int *displs_down = (int*) malloc(count_down * sizeof(int));
     int base_down_send = IDX(1,1,1, full_y, full_x);
     for (int k = 1; k <= local_nz; k++) {
         blklens_down[k-1] = local_nx;  // contiguous block in each plane
         int pos = IDX(k,1,1, full_y, full_x);
         displs_down[k-1] = pos - base_down_send;
     }
     MPI_Datatype down_send;
     MPI_Type_indexed(count_down, blklens_down, displs_down, MPI_FLOAT, &down_send);
     MPI_Type_commit(&down_send);
     free(blklens_down); free(displs_down);
     

     int count_down_recv = local_nz;
     int *blklens_down_recv = (int*) malloc(count_down_recv * sizeof(int));
     int *displs_down_recv = (int*) malloc(count_down_recv * sizeof(int));
     int base_down_recv = IDX(1,0,1, full_y, full_x);
     for (int k = 1; k <= local_nz; k++) {
         blklens_down_recv[k-1] = local_nx;
         int pos = IDX(k,0,1, full_y, full_x);
         displs_down_recv[k-1] = pos - base_down_recv;
     }
     MPI_Datatype down_recv;
     MPI_Type_indexed(count_down_recv, blklens_down_recv, displs_down_recv, MPI_FLOAT, &down_recv);
     MPI_Type_commit(&down_recv);
     free(blklens_down_recv); free(displs_down_recv);
     
     int count_up = local_nz;
     int *blklens_up = (int*) malloc(count_up * sizeof(int));
     int *displs_up = (int*) malloc(count_up * sizeof(int));
     int base_up_send = IDX(1,local_ny,1, full_y, full_x);
     for (int k = 1; k <= local_nz; k++) {
         blklens_up[k-1] = local_nx;
         int pos = IDX(k,local_ny,1, full_y, full_x);
         displs_up[k-1] = pos - base_up_send;
     }
     MPI_Datatype up_send;
     MPI_Type_indexed(count_up, blklens_up, displs_up, MPI_FLOAT, &up_send);
     MPI_Type_commit(&up_send);
     free(blklens_up); free(displs_up);
    
     int count_up_recv = local_nz;
     int *blklens_up_recv = (int*) malloc(count_up_recv * sizeof(int));
     int *displs_up_recv = (int*) malloc(count_up_recv * sizeof(int));
     int base_up_recv = IDX(1,local_ny+1,1, full_y, full_x);
     for (int k = 1; k <= local_nz; k++) {
         blklens_up_recv[k-1] = local_nx;
         int pos = IDX(k,local_ny+1,1, full_y, full_x);
         displs_up_recv[k-1] = pos - base_up_recv;
     }
     MPI_Datatype up_recv;
     MPI_Type_indexed(count_up_recv, blklens_up_recv, displs_up_recv, MPI_FLOAT, &up_recv);
     MPI_Type_commit(&up_recv);
     free(blklens_up_recv); free(displs_up_recv);
     
     /* --- Z-DIRECTION --- */
     int count_front = local_ny;
     int *blklens_front = (int*) malloc(count_front * sizeof(int));
     int *displs_front = (int*) malloc(count_front * sizeof(int));
     int base_front_send = IDX(1,1,1, full_y, full_x);
     for (int j = 1; j <= local_ny; j++) {
         blklens_front[j-1] = local_nx;
         int pos = IDX(1, j, 1, full_y, full_x);
         displs_front[j-1] = pos - base_front_send;
     }
     MPI_Datatype front_send;
     MPI_Type_indexed(count_front, blklens_front, displs_front, MPI_FLOAT, &front_send);
     MPI_Type_commit(&front_send);
     free(blklens_front); free(displs_front);
     

     int count_front_recv = local_ny;
     int *blklens_front_recv = (int*) malloc(count_front_recv * sizeof(int));
     int *displs_front_recv = (int*) malloc(count_front_recv * sizeof(int));
     int base_front_recv = IDX(0,1,1, full_y, full_x);
     for (int j = 1; j <= local_ny; j++) {
         blklens_front_recv[j-1] = local_nx;
         int pos = IDX(0, j, 1, full_y, full_x);
         displs_front_recv[j-1] = pos - base_front_recv;
     }
     MPI_Datatype front_recv;
     MPI_Type_indexed(count_front_recv, blklens_front_recv, displs_front_recv, MPI_FLOAT, &front_recv);
     MPI_Type_commit(&front_recv);
     free(blklens_front_recv); free(displs_front_recv);
     

     int count_back = local_ny;
     int *blklens_back = (int*) malloc(count_back * sizeof(int));
     int *displs_back = (int*) malloc(count_back * sizeof(int));
     int base_back_send = IDX(local_nz,1,1, full_y, full_x);
     for (int j = 1; j <= local_ny; j++) {
         blklens_back[j-1] = local_nx;
         int pos = IDX(local_nz, j, 1, full_y, full_x);
         displs_back[j-1] = pos - base_back_send;
     }
     MPI_Datatype back_send;
     MPI_Type_indexed(count_back, blklens_back, displs_back, MPI_FLOAT, &back_send);
     MPI_Type_commit(&back_send);
     free(blklens_back); free(displs_back);
     
     int count_back_recv = local_ny;
     int *blklens_back_recv = (int*) malloc(count_back_recv * sizeof(int));
     int *displs_back_recv = (int*) malloc(count_back_recv * sizeof(int));
     int base_back_recv = IDX(local_nz+1,1,1, full_y, full_x);
     for (int j = 1; j <= local_ny; j++) {
         blklens_back_recv[j-1] = local_nx;
         int pos = IDX(local_nz+1, j, 1, full_y, full_x);
         displs_back_recv[j-1] = pos - base_back_recv;
     }
     MPI_Datatype back_recv;
     MPI_Type_indexed(count_back_recv, blklens_back_recv, displs_back_recv, MPI_FLOAT, &back_recv);
     MPI_Type_commit(&back_recv);
     free(blklens_back_recv); free(displs_back_recv);
     
     // Phase 4: Send and recv data from neighbours
     MPI_Request reqs[12];
     MPI_Status stats[12];
     int req_count, nb;
     
     for (int t = 0; t < NC; t++) {
         float *curr = full_vol_data + t * full_vol;
         req_count = 0;
         
         /* X-direction */
         nb = get_neighbor_rank(rank, rx, ry, rz, -1, 0, 0, PX, PY, PZ);
         if (nb != MPI_PROC_NULL) {
             MPI_Irecv(curr + base_left_recv, 1, left_recv, nb, 101, MPI_COMM_WORLD, &reqs[req_count++]);
             MPI_Isend(curr + base_left_send, 1, left_send, nb, 102, MPI_COMM_WORLD, &reqs[req_count++]);
         }
         nb = get_neighbor_rank(rank, rx, ry, rz, +1, 0, 0, PX, PY, PZ);
         if (nb != MPI_PROC_NULL) {
             MPI_Irecv(curr + base_right_recv, 1, right_recv, nb, 102, MPI_COMM_WORLD, &reqs[req_count++]);
             MPI_Isend(curr + base_right_send, 1, right_send, nb, 101, MPI_COMM_WORLD, &reqs[req_count++]);
         }
         
         /* Y-direction */
         nb = get_neighbor_rank(rank, rx, ry, rz, 0, -1, 0, PX, PY, PZ);
         if (nb != MPI_PROC_NULL) {
             MPI_Irecv(curr + base_down_recv, 1, down_recv, nb, 103, MPI_COMM_WORLD, &reqs[req_count++]);
             MPI_Isend(curr + base_down_send, 1, down_send, nb, 104, MPI_COMM_WORLD, &reqs[req_count++]);
         }
         nb = get_neighbor_rank(rank, rx, ry, rz, 0, +1, 0, PX, PY, PZ);
         if (nb != MPI_PROC_NULL) {
             MPI_Irecv(curr + base_up_recv, 1, up_recv, nb, 104, MPI_COMM_WORLD, &reqs[req_count++]);
             MPI_Isend(curr + base_up_send, 1, up_send, nb, 103, MPI_COMM_WORLD, &reqs[req_count++]);
         }
         
         /* Z-direction */
         nb = get_neighbor_rank(rank, rx, ry, rz, 0, 0, -1, PX, PY, PZ);
         if (nb != MPI_PROC_NULL) {
             MPI_Irecv(curr + base_front_recv, 1, front_recv, nb, 105, MPI_COMM_WORLD, &reqs[req_count++]);
             MPI_Isend(curr + base_front_send, 1, front_send, nb, 106, MPI_COMM_WORLD, &reqs[req_count++]);
         }
         nb = get_neighbor_rank(rank, rx, ry, rz, 0, 0, +1, PX, PY, PZ);
         if (nb != MPI_PROC_NULL) {
             MPI_Irecv(curr + base_back_recv, 1, back_recv, nb, 106, MPI_COMM_WORLD, &reqs[req_count++]);
             MPI_Isend(curr + base_back_send, 1, back_send, nb, 105, MPI_COMM_WORLD, &reqs[req_count++]);
         }
         
         MPI_Waitall(req_count, reqs, stats);
     }
     
     // Phase 5: Main Computation
 
     int *local_minima_count = (int*) calloc(NC, sizeof(int));
     int *local_maxima_count = (int*) calloc(NC, sizeof(int));
     float *local_global_min = (float*) malloc(sizeof(float) * NC);
     float *local_global_max = (float*) malloc(sizeof(float) * NC);
     for (int t = 0; t < NC; t++) {
         local_global_min[t] = FLT_MAX;
         local_global_max[t] = -FLT_MAX;
     }
     for (int t = 0; t < NC; t++) {
        float *curr = full_vol_data + t * full_vol;
        for (int k = 1; k <= local_nz; k++) {
            for (int j = 1; j <= local_ny; j++) {
                for (int i = 1; i <= local_nx; i++) {
                    int global_i = rx * local_nx + (i - 1);
                    int global_j = ry * local_ny + (j - 1);
                    int global_k = rz * local_nz + (k - 1);
                    float center = curr[IDX(k, j, i, full_y, full_x)];
                    int is_local_min = 1, is_local_max = 1;
    
                    for (int dk = -1; dk <= 1; dk++) {
                        int gk = global_k + dk;
                        if (gk < 0 || gk >= NZ) continue; // skip out-of-bound neighbors
                        for (int dj = -1; dj <= 1; dj++) {
                            int gj = global_j + dj;
                            if (gj < 0 || gj >= NY) continue;
                            for (int di = -1; di <= 1; di++) {
                                int gi = global_i + di;
                                if (gi < 0 || gi >= NX) continue;
                                if (di == 0 && dj == 0 && dk == 0) continue;
                                if (abs(di) + abs(dj) + abs(dk) != 1) continue; // consider only 6 neighbors
                                
                                float neighbor = curr[IDX(k + dk, j + dj, i + di, full_y, full_x)];
                                if (neighbor <= center) is_local_min = 0;
                                if (neighbor >= center) is_local_max = 0;
                            }
                        }
                    }
    
                    if (is_local_min) local_minima_count[t]++;
                    if (is_local_max) local_maxima_count[t]++;
                    if (center < local_global_min[t]) local_global_min[t] = center;
                    if (center > local_global_max[t]) local_global_max[t] = center;
                }
            }
        }
    }
    
     free(full_vol_data);
     
     // Phase 6: Summing num of local extremas and computing max time 
     int *global_minima_count = (int*) malloc(sizeof(int) * NC);
     int *global_maxima_count = (int*) malloc(sizeof(int) * NC);
     float *global_global_min = (float*) malloc(sizeof(float) * NC);
     float *global_global_max = (float*) malloc(sizeof(float) * NC);
     for (int t = 0; t < NC; t++) {
         MPI_Reduce(&local_minima_count[t], &global_minima_count[t], 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
         MPI_Reduce(&local_maxima_count[t], &global_maxima_count[t], 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
         MPI_Reduce(&local_global_min[t], &global_global_min[t], 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
         MPI_Reduce(&local_global_max[t], &global_global_max[t], 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
     }
     free(local_minima_count);
     free(local_maxima_count);
     free(local_global_min);
     free(local_global_max);
     
     calc_end = MPI_Wtime();
     double read_time = read_end - start_time;
     double comp_time = calc_end - read_end;
     double total_time = calc_end - start_time;
     double max_read_time, max_comp_time, max_total_time;
     MPI_Reduce(&read_time, &max_read_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
     MPI_Reduce(&comp_time, &max_comp_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
     MPI_Reduce(&total_time, &max_total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
     
     if (rank == 0) {
         FILE *out = fopen(output_file, "w");
         if (!out) {
             fprintf(stderr, "Error: unable to open output file %s\n", output_file);
             MPI_Abort(MPI_COMM_WORLD, 1);
         }
         // Line 1: (minima count, maxima count) per time step.
         for (int t = 0; t < NC; t++) {
             fprintf(out, "(%d, %d)%s", global_minima_count[t], global_maxima_count[t],
                     (t == NC-1) ? "" : ", ");
         }
         fprintf(out, "\n");
         // Line 2: (global min, global max) per time step.
         for (int t = 0; t < NC; t++) {
             fprintf(out, "(%f, %f)%s", global_global_min[t], global_global_max[t],
                     (t == NC-1) ? "" : ", ");
         }
         fprintf(out, "\n");
         // Line 3: Timing: read/distribution, computation, total.
         fprintf(out, "%lf, %lf, %lf\n", max_read_time, max_comp_time, max_total_time);
         fclose(out);
         free(global_minima_count);
         free(global_maxima_count);
         free(global_global_min);
         free(global_global_max);
     } else {
         free(global_minima_count);
         free(global_maxima_count);
         free(global_global_min);
         free(global_global_max);
     }
     
     // Free all derived datatypes.
     MPI_Type_free(&left_send);
     MPI_Type_free(&left_recv);
     MPI_Type_free(&right_send);
     MPI_Type_free(&right_recv);
     MPI_Type_free(&down_send);
     MPI_Type_free(&down_recv);
     MPI_Type_free(&up_send);
     MPI_Type_free(&up_recv);
     MPI_Type_free(&front_send);
     MPI_Type_free(&front_recv);
     MPI_Type_free(&back_send);
     MPI_Type_free(&back_recv);
     
     MPI_Finalize();
     return 0;
 }
