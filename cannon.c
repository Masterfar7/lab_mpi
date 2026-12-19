// Задача 2: умножение матриц алгоритмом Кэннона (MPI).
// Сборка: mpicc -O2 -o cannon cannon.c -lm
// Запуск: mpirun -np P ./cannon   (P = 1, 4, 9, 16, 36 или 64)
// Вывод (CSV): cannon,n,p,время_в_секундах
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define WORLD MPI_COMM_WORLD
#define D MPI_DOUBLE
static int rank, p, q;
static double *array(int n) {
    double *v = calloc(n, sizeof(double));
    if (!v) MPI_Abort(WORLD, 2);
    return v;
}

// Целые элементы обеспечивают точное сравнение сумм в double.
static double value(int i, int j) { return (i*37+j*17+i*j%23)%31-15; }

static void multiply(double *a, double *b, double *c, int m) {
    for (int i=0;i<m;i++)
        for (int k=0;k<m;k++)
            for (int j=0;j<m;j++)
                c[i*m+j] += a[i*m+k]*b[k*m+j];
}

static void shift(double *a, int size, MPI_Comm grid, int dim, int steps) {
    int from,to;
    MPI_Cart_shift(grid,dim,-steps,&from,&to);
    MPI_Sendrecv_replace(a,size,D,to,0,from,0,grid,MPI_STATUS_IGNORE);
}

static void cannon(double *a,double *b,double *c,int m,MPI_Comm grid) {
    shift(a,m*m,grid,1,rank/q);
    shift(b,m*m,grid,0,rank%q);
    for (int k=0;k<q;k++) {
        multiply(a,b,c,m);
        if (k+1<q) {
            shift(a,m*m,grid,1,1);
            shift(b,m*m,grid,0,1);
        }
    }
}

static int compare(const void *a,const void *b) {
    double x=*(const double*)a,y=*(const double*)b;
    return (x>y)-(x<y);
}

static void benchmark(int n) {
    int h=n/q,r=rank/q,s=rank%q,count=h*h;
    MPI_Comm grid;
    MPI_Cart_create(WORLD,2,(int[]){q,q},(int[]){1,1},0,&grid);
    double *a=array(count),*b=array(count),*c=array(count);
    double *out=array(n*n),*ref=array(n*n);
    if (!rank) {
        double *u=array(n*n),*v=array(n*n);
        for (int i=0;i<n;i++) for (int j=0;j<n;j++) {
            u[i*n+j]=value(i,j);
            v[i*n+j]=value(j,i+3);
        }
        multiply(u,v,ref,n);
        free(u); free(v);
    }
    double times[7];
    for (int trial=-1;trial<7;trial++) {   // trial=-1 - прогрев, не учитывается
        // Блоки A и B сдвигаются на месте, поэтому на каждом запуске заполняем заново.
        for (int i=0;i<h;i++) for (int j=0;j<h;j++) {
            a[i*h+j]=value(r*h+i,s*h+j);
            b[i*h+j]=value(s*h+j,r*h+i+3);
        }
        MPI_Barrier(WORLD);
        double start=MPI_Wtime();
        memset(c,0,count*sizeof(double));
        cannon(a,b,c,h,grid);
        MPI_Gather(c,count,D,out,count,D,0,WORLD);
        double elapsed=MPI_Wtime()-start,slow;
        MPI_Reduce(&elapsed,&slow,1,D,MPI_MAX,0,WORLD);
        if (!rank) {
            if (trial>=0) times[trial]=slow;
            for (int i=0;i<n*n;i++) {
                // Gather возвращает блоки в порядке рангов.
                int y=i/n,z=i%n;
                int idx=((y/h)*q+z/h)*count+(y%h)*h+z%h;
                if (out[idx]!=ref[i]) {
                    fprintf(stderr,"Mismatch cannon at %d\n",i);
                    MPI_Abort(WORLD,3);
                }
            }
        }
    }
    if (!rank) {
        qsort(times,7,sizeof(double),compare);
        printf("cannon,%d,%d,%.9f\n",n,p,times[3]);
        fflush(stdout);
    }
    free(a); free(b); free(c); free(out); free(ref);
    MPI_Comm_free(&grid);
}

int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(WORLD,&rank); MPI_Comm_size(WORLD,&p);
    q=(int)sqrt(p);
    if (q*q!=p || 576%p) {
        if (!rank) fprintf(stderr,"Use p=1,4,9,16,36 or 64\n");
        MPI_Finalize(); return 1;
    }
    for (int n=144;n<=1152;n*=2)
        benchmark(n);
    MPI_Finalize();
}
