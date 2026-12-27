// Same algorithm as kern.c, stepping up to 8 records of one deck together so that the dense matrix-vector product becomes a matrix-matrix product.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NH 15
#define LN 8
typedef double v8 __attribute__((vector_size(64)));
static void gemm(int n,const double*restrict G,const v8*restrict R,v8*restrict Y){
  int i=0;
  for(;i+12<=n;i+=12){ const double*g=G+(size_t)i*n; v8 a0={0},a1={0},a2={0},a3={0},a4={0},a5={0},a6={0},a7={0},a8={0},a9={0},a10={0},a11={0};
    for(int j=0;j<n;j++){v8 r=R[j]; a0+=g[j]*r;a1+=g[j+n]*r;a2+=g[j+2*n]*r;a3+=g[j+3*n]*r;a4+=g[j+4*n]*r;a5+=g[j+5*n]*r;a6+=g[j+6*n]*r;a7+=g[j+7*n]*r;a8+=g[j+8*n]*r;a9+=g[j+9*n]*r;a10+=g[j+10*n]*r;a11+=g[j+11*n]*r;}
    Y[i]=a0;Y[i+1]=a1;Y[i+2]=a2;Y[i+3]=a3;Y[i+4]=a4;Y[i+5]=a5;Y[i+6]=a6;Y[i+7]=a7;Y[i+8]=a8;Y[i+9]=a9;Y[i+10]=a10;Y[i+11]=a11; }
  for(;i<n;i++){const double*g=G+(size_t)i*n;v8 a={0};for(int j=0;j<n;j++)a+=g[j]*R[j];Y[i]=a;}
}
typedef struct{int nc;int c[12];double N[3][12];double x;} Pt;
static void point(Pt*p,double x,double y,double L,double le,int n_el,double zt,const int*dof){
  double xx=x<0?0:(x>L?L:x); int i=(int)(xx/le); if(i>n_el-1)i=n_el-1; double xi=(xx-i*le)/le; p->nc=0;p->x=x;
  for(int e=0;e<2;e++){int nd=i+e;double w=e?xi:1-xi;const int*d=dof+6*nd;
    double wt[3][6]={{w,0,0,0,zt*w,-y*w},{0,w,0,-zt*w,0,0},{0,0,w,y*w,0,0}};
    for(int k=0;k<6;k++){ if(d[k]<0)continue; double a=wt[0][k],b=wt[1][k],c=wt[2][k]; if(a==0&&b==0&&c==0)continue;
      p->c[p->nc]=d[k];p->N[0][p->nc]=a;p->N[1][p->nc]=b;p->N[2][p->nc]=c;p->nc++;}}
}
static void pair(const Pt*p,const Pt*q,int n,const double*G,double*D){ // D(3x3)=Np G[cp,cq] Nq'
  for(int a=0;a<3;a++)for(int b=0;b<3;b++){double t=0;for(int i=0;i<p->nc;i++){double u=p->N[a][i];if(u==0)continue;const double*g=G+(size_t)p->c[i]*n;double s=0;for(int j=0;j<q->nc;j++)s+=g[q->c[j]]*q->N[b][j];t+=u*s;}D[3*a+b]=t;}
}
static void solve(int n,double*A,double*b){
  for(int k=0;k<n;k++){int p=k;for(int i=k+1;i<n;i++)if(fabs(A[i*n+k])>fabs(A[p*n+k]))p=i;
    if(p!=k){for(int j=0;j<n;j++){double t=A[k*n+j];A[k*n+j]=A[p*n+j];A[p*n+j]=t;}double t=b[k];b[k]=b[p];b[p]=t;}
    for(int i=k+1;i<n;i++){double f=A[i*n+k]/A[k*n+k];for(int j=k;j<n;j++)A[i*n+j]-=f*A[k*n+j];b[i]-=f*b[k];}}
  for(int i=n-1;i>=0;i--){double s=b[i];for(int j=i+1;j<n;j++)s-=A[i*n+j]*b[j];b[i]=s/A[i*n+i];}
}
typedef struct{double q[NH],qd[NH],q2[NH];Pt P[2];double D[4][9];} Body;
// arrays per record are padded to nmax steps: H[m][nl][nlead+nmax], fx/g/wt[m][2][nmax], F3[m][3][nmax], out[m][nmax][15]
int coupled_batch(int m,int n,const double*G,const int*Cp,const int*Ci,const double*Cx,const double*Md,int nl,const double*Pl,const double*H,
  int nlead,const int*ns,int nmax,double dt,const double*Gh,const double*Cf,const double*Mh,const double*kleg,const double*cleg,
  const double*fx,const double*fy,const double*g,const double*wt,const double*F3,double Pw,double L,int n_el,double le,double zt,const int*dof,double*out){
  const double b_=.25,g_=.5; double a0=1/(b_*dt*dt),a1=g_/(b_*dt),a2=1/(b_*dt),a3=1/(2*b_)-1,a4=g_/b_-1,a5=dt*(g_/(2*b_)-1);
  size_t sz=((size_t)n*LN*8*8+63)/64*64; double*W=aligned_alloc(64,sz);memset(W,0,sz);
  v8*u=(v8*)W,*ud=u+n,*u2=u+2*n,*hu=u+3*n,*rb=u+4*n,*ub=u+5*n; double*add=(double*)(u+6*n);
  Body*B=calloc(m,sizeof(Body));for(int r=0;r<m;r++)B[r].P[0].x=B[r].P[1].x=-1e30;
  int*lc=malloc(sizeof(int)*nl*64),*ln=malloc(sizeof(int)*(nl+1));double*lv=malloc(sizeof(double)*nl*64);
  for(int l=0;l<nl;l++){ln[l]=0;for(int i=0;i<n;i++)if(Pl[(size_t)l*n+i]!=0){lc[l*64+ln[l]]=i;lv[l*64+ln[l]]=Pl[(size_t)l*n+i];ln[l]++;}}
  int ntot=nlead+nmax;
  for(int s=0;s<ntot;s++){
    for(int i=0;i<n;i++){hu[i]=a1*u[i]+a4*ud[i]+a5*u2[i];rb[i]=Md[i]*(a0*u[i]+a2*ud[i]+a3*u2[i]);}
    for(int i=0;i<n;i++){v8 t={0};for(int k=Cp[i];k<Cp[i+1];k++)t+=Cx[k]*hu[Ci[k]];rb[i]+=t;}
    double*Rb=(double*)rb,*Hu=(double*)hu,*Ub=(double*)ub;
    double gr[LN][6],hq[LN][NH],Ga[LN][6];int nc[LN]={0},side[LN][2],on[LN][2];int act[LN]={0};
    for(int r=0;r<m;r++){
      if(s>=nlead+ns[r])continue;
      for(int l=0;l<nl;l++){double h=H[((size_t)r*nl+l)*ntot+s];for(int k=0;k<ln[l];k++)Rb[(size_t)lc[l*64+k]*LN+r]+=h*lv[l*64+k];}
      if(s<nlead)continue; act[r]=1;int k=s-nlead;Body*b=&B[r];
      for(int i=0;i<NH;i++)hq[r][i]=a1*b->q[i]+a4*b->qd[i]+a5*b->q2[i];
      int moved=0;
      for(int sd=0;sd<2;sd++){size_t o_=((size_t)r*2+sd)*nmax+k;double x=fx[o_],gg=g[o_],w=wt[o_];int o=(x>=0&&x<=L);Pt*p=&b->P[sd];
        if(o&&(gg>0||w>0)&&p->x!=x){point(p,x,fy[sd],L,le,n_el,zt,dof);moved=1;}
        double f[3]={0,0,0};
        if(o&&w>0)for(int a=0;a<3;a++)f[a]=-w*((a==2?Pw:0)+F3[((size_t)r*3+a)*nmax+k]);
        if(gg>0){int c=nc[r]++;side[r][c]=sd;on[r][c]=o;
          for(int a=0;a<3;a++){double rho=hq[r][3*sd+a];if(o)for(int j=0;j<p->nc;j++)rho-=p->N[a][j]*Hu[(size_t)p->c[j]*LN+r];
            Ga[r][3*c+a]=gg*(kleg[sd*3+a]+a1*cleg[sd*3+a]);gr[r][3*c+a]=gg*cleg[sd*3+a]*rho;if(o)f[a]-=gr[r][3*c+a];}}
        if(o&&(gg>0||w>0))for(int j=0;j<p->nc;j++)Rb[(size_t)p->c[j]*LN+r]+=p->N[0][j]*f[0]+p->N[1][j]*f[1]+p->N[2][j]*f[2];
      }
      if(moved)for(int a=0;a<2;a++)for(int c=0;c<2;c++)if(b->P[a].x>-1e29&&b->P[c].x>-1e29)pair(&b->P[a],&b->P[c],n,G,b->D[2*a+c]);
    }
    gemm(n,G,rb,ub);
    for(int r=0;r<m;r++){ if(!act[r])continue; int k=s-nlead;Body*b=&B[r];double rh[NH],qb[NH],qn[NH],fc[6]={0};int M=3*nc[r],hp[6];
      for(int i=0;i<NH;i++){double t=Mh[i]*(a0*b->q[i]+a2*b->qd[i]+a3*b->q2[i]);for(int j=0;j<NH;j++)t+=Cf[i*NH+j]*hq[r][j];rh[i]=t;}
      for(int c=0;c<nc[r];c++)for(int a=0;a<3;a++){hp[3*c+a]=3*side[r][c]+a;rh[hp[3*c+a]]+=gr[r][3*c+a];}
      for(int i=0;i<NH;i++){double t=0;for(int j=0;j<NH;j++)t+=Gh[i*NH+j]*rh[j];qb[i]=t;qn[i]=t;}
      if(M){double A[36],c0[6];for(int j=0;j<M;j++)c0[j]=qb[hp[j]];
        for(int i=0;i<M;i++)for(int j=0;j<M;j++)A[i*M+j]=Gh[hp[i]*NH+hp[j]];
        for(int c=0;c<nc[r];c++)if(on[r][c]){Pt*p=&b->P[side[r][c]];
          for(int a=0;a<3;a++){double t=0;for(int j=0;j<p->nc;j++)t+=p->N[a][j]*Ub[(size_t)p->c[j]*LN+r];c0[3*c+a]-=t;}
          for(int e=0;e<nc[r];e++)if(on[r][e]){const double*D=b->D[2*side[r][c]+side[r][e]];for(int a=0;a<3;a++)for(int q=0;q<3;q++)A[(3*c+a)*M+3*e+q]+=D[3*a+q];}}
        for(int i=0;i<M;i++)for(int j=0;j<M;j++)A[i*M+j]=A[i*M+j]*Ga[r][j]+(i==j);
        solve(M,A,c0);for(int j=0;j<M;j++)fc[j]=Ga[r][j]*c0[j];
        for(int i=0;i<NH;i++){double t=qb[i];for(int j=0;j<M;j++)t-=Gh[i*NH+hp[j]]*fc[j];qn[i]=t;}
        memset(add,0,n*8);int any=0;
        for(int c=0;c<nc[r];c++)if(on[r][c]){Pt*p=&b->P[side[r][c]];any=1;for(int j=0;j<p->nc;j++){double w=p->N[0][j]*fc[3*c]+p->N[1][j]*fc[3*c+1]+p->N[2][j]*fc[3*c+2];const double*gg=G+(size_t)p->c[j]*n;for(int i=0;i<n;i++)add[i]+=w*gg[i];}}
        if(any)for(int i=0;i<n;i++)Ub[(size_t)i*LN+r]+=add[i];
      }
      double*o=out+((size_t)r*nmax+k)*NH;
      for(int i=0;i<NH;i++){double a=a0*(qn[i]-b->q[i])-a2*b->qd[i]-a3*b->q2[i];b->qd[i]+=dt*((1-g_)*b->q2[i]+g_*a);b->q[i]=qn[i];b->q2[i]=a;o[i]=a;}
    }
    for(int i=0;i<n;i++){v8 a=a0*(ub[i]-u[i])-a2*ud[i]-a3*u2[i];ud[i]+=dt*((1-g_)*u2[i]+g_*a);u[i]=ub[i];u2[i]=a;}
  }
  free(W);free(B);free(lc);free(ln);free(lv);return 0;
}
