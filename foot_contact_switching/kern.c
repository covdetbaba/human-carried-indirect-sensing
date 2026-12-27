// Coupled deck-person Newmark stepping: a direct C port of the loop in human_di.run_case (beam deck, no animation).
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NH 15
static inline void matvec(int n,const double*restrict G,const double*restrict r,double*restrict y){
  // G symmetric, stored row-major; column-wise axpy in blocks of 8
  memset(y,0,n*sizeof(double)); int j=0;
  for(;j+8<=n;j+=8){
    const double*a=G+(size_t)j*n; double r0=r[j],r1=r[j+1],r2=r[j+2],r3=r[j+3],r4=r[j+4],r5=r[j+5],r6=r[j+6],r7=r[j+7];
    for(int i=0;i<n;i++) y[i]+=a[i]*r0+a[i+n]*r1+a[i+2*n]*r2+a[i+3*n]*r3+a[i+4*n]*r4+a[i+5*n]*r5+a[i+6*n]*r6+a[i+7*n]*r7;
  }
  for(;j<n;j++){const double*a=G+(size_t)j*n;double r0=r[j];for(int i=0;i<n;i++)y[i]+=a[i]*r0;}
}
typedef struct{int nc;int c[12];double N[3][12];double x;int ok;} Pt;
static void point(Pt*p,double x,double y,double L,double le,int n_el,double zt,const int*dof){
  if(x<0)x=0; if(x>L)x=L; int i=(int)(x/le); if(i>n_el-1)i=n_el-1; double xi=(x-i*le)/le;
  p->nc=0;
  for(int e=0;e<2;e++){int nd=i+e;double w=e?xi:1-xi;const int*d=dof+6*nd;
    double wt[3][6]={{w,0,0,0,zt*w,-y*w},{0,w,0,-zt*w,0,0},{0,0,w,y*w,0,0}};
    for(int k=0;k<6;k++){ if(d[k]<0)continue; double a=wt[0][k],b=wt[1][k],c=wt[2][k]; if(a==0&&b==0&&c==0)continue;
      p->c[p->nc]=d[k];p->N[0][p->nc]=a;p->N[1][p->nc]=b;p->N[2][p->nc]=c;p->nc++;}}
}
static void gn(const Pt*p,int n,const double*G,double*GN){ // GN: 3 rows of n
  memset(GN,0,3*n*sizeof(double));
  for(int a=0;a<3;a++)for(int k=0;k<p->nc;k++){double w=p->N[a][k];if(w==0)continue;const double*g=G+(size_t)p->c[k]*n;double*o=GN+a*n;for(int i=0;i<n;i++)o[i]+=w*g[i];}
}
static void solve(int n,double*A,double*b){ // partial pivoting, row-major n x n (n<=6)
  for(int k=0;k<n;k++){int p=k;for(int i=k+1;i<n;i++)if(fabs(A[i*n+k])>fabs(A[p*n+k]))p=i;
    if(p!=k){for(int j=0;j<n;j++){double t=A[k*n+j];A[k*n+j]=A[p*n+j];A[p*n+j]=t;}double t=b[k];b[k]=b[p];b[p]=t;}
    for(int i=k+1;i<n;i++){double f=A[i*n+k]/A[k*n+k];if(f==0)continue;for(int j=k;j<n;j++)A[i*n+j]-=f*A[k*n+j];b[i]-=f*b[k];}}
  for(int i=n-1;i>=0;i--){double s=b[i];for(int j=i+1;j<n;j++)s-=A[i*n+j]*b[j];b[i]=s/A[i*n+i];}
}
int coupled(int n,const double*G,const int*Cp,const int*Ci,const double*Cx,const double*Md,int nl,const double*GR,const double*H,
  int nlead,int ns,double dt,const double*Gh,const double*Cf,const double*Mh,const double*kleg,const double*cleg,
  const double*fx,const double*fy,const double*g,const double*wt,const double*F3,double Pw,double L,int n_el,double le,double zt,const int*dof,double*out){
  const double b_=.25,g_=.5; double a0=1/(b_*dt*dt),a1=g_/(b_*dt),a2=1/(b_*dt),a3=1/(2*b_)-1,a4=g_/b_-1,a5=dt*(g_/(2*b_)-1);
  double*W=aligned_alloc(64,((size_t)(14*n)*8+63)/64*64); double*u=W,*ud=W+n,*u2=W+2*n,*hu=W+3*n,*rb=W+4*n,*ub=W+5*n,*GN[2]={W+6*n,W+9*n},*un=W+12*n;
  memset(W,0,(size_t)14*n*8); double q[NH]={0},qd[NH]={0},q2[NH]={0}; Pt P[2]; P[0].ok=P[1].ok=0; P[0].x=P[1].x=-1e30;
  int ntot=nlead+ns;
  for(int s=0;s<ntot;s++){
    for(int i=0;i<n;i++){hu[i]=a1*u[i]+a4*ud[i]+a5*u2[i]; rb[i]=Md[i]*(a0*u[i]+a2*ud[i]+a3*u2[i]);}
    for(int i=0;i<n;i++){double t=0;for(int k=Cp[i];k<Cp[i+1];k++)t+=Cx[k]*hu[Ci[k]];rb[i]+=t;}
    matvec(n,G,rb,ub);
    for(int l=0;l<nl;l++){double h=H[(size_t)l*ntot+s];const double*r=GR+(size_t)l*n;for(int i=0;i<n;i++)ub[i]+=h*r[i];}
    if(s>=nlead){ int k=s-nlead;
      double hq[NH],rh[NH],qb[NH],qn[NH];
      for(int i=0;i<NH;i++)hq[i]=a1*q[i]+a4*qd[i]+a5*q2[i];
      for(int i=0;i<NH;i++){double t=Mh[i]*(a0*q[i]+a2*qd[i]+a3*q2[i]);for(int j=0;j<NH;j++)t+=Cf[i*NH+j]*hq[j];rh[i]=t;}
      int nc=0,side[2],on[2];
      for(int sd=0;sd<2;sd++){double x=fx[(size_t)sd*ns+k],gg=g[(size_t)sd*ns+k],w=wt[(size_t)sd*ns+k];int o=(x>=0&&x<=L);
        if(o&&(gg>0||w>0)&&P[sd].x!=x){point(&P[sd],x,fy[sd],L,le,n_el,zt,dof);gn(&P[sd],n,G,GN[sd]);P[sd].x=x;}
        if(o&&w>0){for(int a=0;a<3;a++){double f=-w*((a==2?Pw:0)+F3[(size_t)a*ns+k]);const double*r=GN[sd]+a*n;for(int i=0;i<n;i++)ub[i]+=f*r[i];}}
        if(gg>0){side[nc]=sd;on[nc]=o;nc++;}
      }
      double fc[6]={0},gr[6]={0};
      if(nc){int m=3*nc;double Ga[6],rho[6];int hp[6];
        for(int c=0;c<nc;c++)for(int a=0;a<3;a++){int sd=side[c];double gg=g[(size_t)sd*ns+k];Ga[3*c+a]=gg*(kleg[sd*3+a]+a1*cleg[sd*3+a]);hp[3*c+a]=3*sd+a;rho[3*c+a]=hq[3*sd+a];
          if(on[c]){Pt*p=&P[sd];double t=0;for(int j=0;j<p->nc;j++)t+=p->N[a][j]*hu[p->c[j]];rho[3*c+a]-=t;}
          gr[3*c+a]=gg*cleg[sd*3+a]*rho[3*c+a];}
        for(int c=0;c<nc;c++)if(on[c])for(int a=0;a<3;a++){double f=gr[3*c+a];const double*r=GN[side[c]]+a*n;for(int i=0;i<n;i++)ub[i]-=f*r[i];}
        for(int j=0;j<m;j++)rh[hp[j]]+=gr[j];
        for(int i=0;i<NH;i++){double t=0;for(int j=0;j<NH;j++)t+=Gh[i*NH+j]*rh[j];qb[i]=t;}
        double A[36],c0[6];
        for(int j=0;j<m;j++)c0[j]=qb[hp[j]];
        for(int i=0;i<m;i++)for(int j=0;j<m;j++)A[i*m+j]=Gh[hp[i]*NH+hp[j]];
        for(int c=0;c<nc;c++)if(on[c]){Pt*p=&P[side[c]];for(int a=0;a<3;a++){double t=0;for(int j=0;j<p->nc;j++)t+=p->N[a][j]*ub[p->c[j]];c0[3*c+a]-=t;
            for(int e=0;e<nc;e++)if(on[e])for(int b=0;b<3;b++){const double*r=GN[side[e]]+b*n;double t2=0;for(int j=0;j<p->nc;j++)t2+=p->N[a][j]*r[p->c[j]];A[(3*c+a)*m+3*e+b]+=t2;}}}
        for(int i=0;i<m;i++)for(int j=0;j<m;j++)A[i*m+j]=A[i*m+j]*Ga[j]+(i==j);
        solve(m,A,c0); for(int j=0;j<m;j++)fc[j]=Ga[j]*c0[j];
        for(int i=0;i<NH;i++){double t=qb[i];for(int j=0;j<m;j++)t-=Gh[i*NH+hp[j]]*fc[j];qn[i]=t;}
        for(int c=0;c<nc;c++)if(on[c])for(int a=0;a<3;a++){double f=fc[3*c+a];const double*r=GN[side[c]]+a*n;for(int i=0;i<n;i++)ub[i]+=f*r[i];}
      } else for(int i=0;i<NH;i++){double t=0;for(int j=0;j<NH;j++)t+=Gh[i*NH+j]*rh[j];qn[i]=t;}
      for(int i=0;i<NH;i++){double a=a0*(qn[i]-q[i])-a2*qd[i]-a3*q2[i];qd[i]+=dt*((1-g_)*q2[i]+g_*a);q[i]=qn[i];q2[i]=a;out[(size_t)k*NH+i]=a;}
    }
    for(int i=0;i<n;i++){double a=a0*(ub[i]-u[i])-a2*ud[i]-a3*u2[i];ud[i]+=dt*((1-g_)*u2[i]+g_*a);u[i]=ub[i];u2[i]=a;}
  }
  free(W); return 0;
}
