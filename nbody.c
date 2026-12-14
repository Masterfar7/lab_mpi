#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define WORLD MPI_COMM_WORLD
static void fail(const char *msg) {
    fprintf(stderr,"%s\n",msg);
    MPI_Abort(WORLD,1);
}

int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    int rank,p,n=0;
    MPI_Comm_rank(WORLD,&rank);
    MPI_Comm_size(WORLD,&p);
    if (argc!=5) fail("Usage: nbody tend input dt output.csv");
    double end=strtod(argv[1],NULL),step=strtod(argv[3],NULL);
    double steps=ceil(end/step);
    if (!(end>0 && step>0 && steps>=1 && steps<=1e9)) fail("Invalid time");
    double dt=end/steps;
    FILE *in=NULL,*out=NULL;
    if (!rank) {
        in=fopen(argv[2],"r");
        if (!in || fscanf(in,"%d",&n)!=1 || n<1 || n>10000000) fail("Invalid N");
    }
    MPI_Bcast(&n,1,MPI_INT,0,WORLD);
    double *mass=calloc(n,sizeof(double));
    double (*x)[3]=calloc(n,sizeof(*x)),(*v)[3]=calloc(n,sizeof(*v));
    int *counts=calloc(p,sizeof(int)),*offset=calloc(p,sizeof(int));
    if (!mass || !x || !v || !counts || !offset) fail("Allocation failed");
    if (!rank) {
        for (int i=0;i<n;i++) {
            if (fscanf(in,"%lf%lf%lf%lf%lf%lf%lf",&mass[i],&x[i][0],&x[i][1],
                       &x[i][2],&v[i][0],&v[i][1],&v[i][2])!=7 || !(mass[i]>0))
                fail("Invalid body");
        }
        fclose(in);
        out=fopen(argv[4],"w");
        if (!out) fail("Cannot open output");
        fprintf(out,"t");
        for (int i=0;i<n;i++) fprintf(out,",x%d,y%d,z%d",i,i,i);
        fprintf(out,"\n");
    }
    MPI_Bcast(mass,n,MPI_DOUBLE,0,WORLD);
    MPI_Bcast(x,3*n,MPI_DOUBLE,0,WORLD);
    for (int k=0;k<p;k++) {
        counts[k]=3*(n/p+(k<n%p));
        if (k) offset[k]=offset[k-1]+counts[k-1];
    }
    int local=counts[rank]/3,first=offset[rank]/3;
    double (*vel)[3]=calloc(local+1,sizeof(*vel)),(*next)[3]=calloc(local+1,sizeof(*next));
    if (!vel || !next) fail("Allocation failed");
    MPI_Scatterv(v,counts,offset,MPI_DOUBLE,vel,3*local,MPI_DOUBLE,0,WORLD);
    free(v);
    for (int t=0;t<=(int)steps;t++) {
        if (!rank) {
            fprintf(out,"%.17g",t==steps?end:t*dt);
            for (int i=0;i<n;i++) fprintf(out,",%.17g,%.17g,%.17g",x[i][0],x[i][1],x[i][2]);
            fprintf(out,"\n");
        }
        if (t==steps) break;
        // Все ускорения зависят только от координат предыдущего шага.
        for (int k=0;k<local;k++) {
            int i=first+k;
            double a[3]={0};
            for (int j=0;j<n;j++) if (i!=j) {
                double d[3],r2=0;
                for (int l=0;l<3;l++) {
                    d[l]=x[j][l]-x[i][l];
                    r2+=d[l]*d[l];
                }
                if (!(r2>0)) fail("Coincident bodies");
                double factor=6.67430e-11*mass[j]/(r2*sqrt(r2));
                for (int l=0;l<3;l++) a[l]+=factor*d[l];
            }
            for (int l=0;l<3;l++) {
                next[k][l]=x[i][l]+dt*vel[k][l];
                vel[k][l]+=dt*a[l];
            }
        }
        MPI_Allgatherv(next,3*local,MPI_DOUBLE,x,counts,offset,MPI_DOUBLE,WORLD);
    }
    if (!rank && fclose(out)) fail("Write failed");
    free(x); free(mass); free(vel); free(next); free(counts); free(offset);
    MPI_Finalize();
}
