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

static void benchmark(int mode,int n) {
    const char *names[]={"rows","columns","blocks","cannon"};
    int nr=mode==0?p:mode==1?1:q, nc=p/nr;
    int h=n/nr,w=n/nc,r=rank/nc,s=rank%nc;
    MPI_Comm row,col,grid;
    MPI_Comm_split(WORLD,r,s,&row);
    MPI_Comm_split(WORLD,s,r,&col);
    MPI_Cart_create(WORLD,2,(int[]){nr,nc},(int[]){1,1},0,&grid);
    int mm=mode==3, count=mm?h*w:h;
    double *a=array(h*w),*b=array(mm?h*w:w),*c=array(count);
    double *x=array(n),*part=array(h),*out=array(mm?n*n:n);
    double *ref=array(mm?n*n:n);
    if (!rank) {
        for (int j=0;j<n;j++) x[j]=vector(j);
        if (mm) {
            double *u=array(n*n),*v=array(n*n);
            for (int i=0;i<n;i++) for (int j=0;j<n;j++) {
                u[i*n+j]=value(i,j);
                v[i*n+j]=value(j,i+3);
            }
            multiply(u,v,ref,n);
            free(u); free(v);
        } else {
            for (int i=0;i<n;i++) for (int j=0;j<n;j++)
                ref[i]+=value(i,j)*x[j];
        }
    }
    double times[7];
    for (int trial=-1;trial<7;trial++) {
        if (trial<0 || mm)
            for (int i=0;i<h;i++) for (int j=0;j<w;j++) {
                a[i*w+j]=value(r*h+i,s*w+j);
                if (mm) b[i*w+j]=value(s*w+j,r*h+i+3);
            }
        MPI_Barrier(WORLD);
        double start=MPI_Wtime();
        memset(c,0,count*sizeof(double));
        if (mm) {
            cannon(a,b,c,h,grid);
            MPI_Gather(c,count,D,out,count,D,0,WORLD);
        } else {
            // Первая строка раздаёт сегменты x, столбцы распространяют их вниз.
            if (!r) MPI_Scatter(x,w,D,b,w,D,0,row);
            if (nr>1) MPI_Bcast(b,w,D,0,col);
            for (int i=0;i<h;i++) for (int j=0;j<w;j++)
                c[i]+=a[i*w+j]*b[j];
            if (nc>1) MPI_Reduce(c,part,h,D,MPI_SUM,0,row);
            if (!s) MPI_Gather(nc>1?part:c,h,D,out,h,D,0,col);
        }
        double elapsed=MPI_Wtime()-start,slow;
        MPI_Reduce(&elapsed,&slow,1,D,MPI_MAX,0,WORLD);
        if (!rank) {
            if (trial>=0) times[trial]=slow;
            for (int i=0;i<(mm?n*n:n);i++) {
                // Gather возвращает блоки в порядке рангов.
                int y=i/n,z=i%n;
                int idx=mm?((y/h)*nc+z/w)*count+(y%h)*w+z%w:i;
                if (out[idx]!=ref[i]) {
                    fprintf(stderr,"Mismatch %s at %d\n",names[mode],i);
                    MPI_Abort(WORLD,3);
                }
            }
        }
    }
    if (!rank) {
        qsort(times,7,sizeof(double),compare);
        printf("%s,%d,%d,%.9f\n",names[mode],n,p,times[3]);
        fflush(stdout);
    }
    free(a); free(b); free(c); free(x); free(part); free(out); free(ref);
    MPI_Comm_free(&row); MPI_Comm_free(&col); MPI_Comm_free(&grid);
}

int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(WORLD,&rank); MPI_Comm_size(WORLD,&p);
    q=(int)sqrt(p);
    if (q*q!=p || 576%p) {
        if (!rank) fprintf(stderr,"Use p=1,4,9,16,36 or 64\n");
        MPI_Finalize(); return 1;
    }
    for (int mode=0;mode<4;mode++)
        for (int n=mode==3?144:576;n<=(mode==3?1152:4608);n*=2)
            benchmark(mode,n);
    MPI_Finalize();
}
