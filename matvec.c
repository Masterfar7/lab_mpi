// Задача 1: умножение матрицы на вектор (MPI), разбиение по строкам, столбцам и блокам.
// Сборка: mpicc -O2 -o matvec matvec.c -lm
// Запуск: mpirun -np P ./matvec   (P = 1, 4, 9, 16, 36 или 64)
// Вывод (CSV): алгоритм,n,p,время_в_секундах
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
static double vector(int j) { return j%13-6; }

static int compare(const void *a,const void *b) {
    double x=*(const double*)a,y=*(const double*)b;
    return (x>y)-(x<y);
}

// mode: 0 - по строкам, 1 - по столбцам, 2 - по блокам
static void benchmark(int mode,int n) {
    const char *names[]={"rows","columns","blocks"};
    int nr=mode==0?p:mode==1?1:q, nc=p/nr;
    int h=n/nr,w=n/nc,r=rank/nc,s=rank%nc;
    MPI_Comm row,col;
    MPI_Comm_split(WORLD,r,s,&row);
    MPI_Comm_split(WORLD,s,r,&col);
    double *a=array(h*w),*b=array(w),*c=array(h);
    double *x=array(n),*part=array(h),*out=array(n),*ref=array(n);
    if (!rank) {
        for (int j=0;j<n;j++) x[j]=vector(j);
        for (int i=0;i<n;i++) for (int j=0;j<n;j++)
            ref[i]+=value(i,j)*x[j];
    }
    for (int i=0;i<h;i++) for (int j=0;j<w;j++)
        a[i*w+j]=value(r*h+i,s*w+j);
    double times[7];
    for (int trial=-1;trial<7;trial++) {   // trial=-1 - прогрев, не учитывается
        MPI_Barrier(WORLD);
        double start=MPI_Wtime();
        memset(c,0,h*sizeof(double));
        // Первая строка раздаёт сегменты x, столбцы распространяют их вниз.
        if (!r) MPI_Scatter(x,w,D,b,w,D,0,row);
        if (nr>1) MPI_Bcast(b,w,D,0,col);
        for (int i=0;i<h;i++) for (int j=0;j<w;j++)
            c[i]+=a[i*w+j]*b[j];
        if (nc>1) MPI_Reduce(c,part,h,D,MPI_SUM,0,row);
        if (!s) MPI_Gather(nc>1?part:c,h,D,out,h,D,0,col);
        double elapsed=MPI_Wtime()-start,slow;
        MPI_Reduce(&elapsed,&slow,1,D,MPI_MAX,0,WORLD);
        if (!rank) {
            if (trial>=0) times[trial]=slow;
            for (int i=0;i<n;i++)
                if (out[i]!=ref[i]) {
                    fprintf(stderr,"Mismatch %s at %d\n",names[mode],i);
                    MPI_Abort(WORLD,3);
                }
        }
    }
    if (!rank) {
        qsort(times,7,sizeof(double),compare);
        printf("%s,%d,%d,%.9f\n",names[mode],n,p,times[3]);
        fflush(stdout);
    }
    free(a); free(b); free(c); free(x); free(part); free(out); free(ref);
    MPI_Comm_free(&row); MPI_Comm_free(&col);
}

int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(WORLD,&rank); MPI_Comm_size(WORLD,&p);
    q=(int)sqrt(p);
    if (q*q!=p || 576%p) {
        if (!rank) fprintf(stderr,"Use p=1,4,9,16,36 or 64\n");
        MPI_Finalize(); return 1;
    }
    for (int mode=0;mode<3;mode++)
        for (int n=576;n<=4608;n*=2)
            benchmark(mode,n);
    MPI_Finalize();
}
