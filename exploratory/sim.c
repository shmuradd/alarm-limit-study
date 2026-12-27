#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static unsigned long long S[2]={88172645463325252ULL,1234567891234567ULL};
static double U(){unsigned long long a=S[0],b=S[1];S[0]=b;a^=a<<23;S[1]=a^b^(a>>17)^(b>>26);return ((S[1]+b)>>11)*(1.0/9007199254740992.0)+1e-17;}
static double N(){return sqrt(-2*log(U()))*cos(6.283185307179586*U());}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
static double lim(double*x,int n){static double t[20000];memcpy(t,x,n*8);qsort(t,n,8,cmp);int k=(int)ceil((n+1)*0.99);if(k>n)k=n;return t[k-1];}
static double ex(double*x,int n,double l){int c=0;for(int i=0;i<n;i++)c+=x[i]>l;return (double)c/n;}
int main(){int D=144,T=28*D;double tau[4]={2,10,30,90};static double x[20000];int M=6000;
 printf("tau H | gap whole | gap first-half | rel whole pass/fail | rel first pass/fail | pass%% | overall whole, first\n");
 for(int a=0;a<4;a++)for(int H=14;H<=28;H*=2){int n=H*D,h=n/2;double pf=exp(-1.0/18),ps=exp(-1.0/(tau[a]*D)),qf=sqrt(1-pf*pf),qs=sqrt(1-ps*ps);
  double c[2]={0},w[2]={0},f[2]={0};
  for(int m=0;m<M;m++){double u=N(),v=N();for(int i=0;i<n+T;i++){x[i]=sqrt(.7)*u+sqrt(.3)*v;u=pf*u+qf*N();v=ps*v+qs*N();}
   double lh=lim(x,h),lw=lim(x,n);int p=ex(x+h,h,lh)<=.02;c[p]++;w[p]+=ex(x+n,T,lw)<=.02;f[p]+=ex(x+n,T,lh)<=.02;}
  printf("%3.0f %d | %5.1f | %5.1f | %.0f/%.0f | %.0f/%.0f | %.0f | %.0f, %.0f\n",tau[a],H,100*(w[1]/c[1]-w[0]/c[0]),100*(f[1]/c[1]-f[0]/c[0]),100*w[1]/c[1],100*w[0]/c[0],100*f[1]/c[1],100*f[0]/c[0],100*c[1]/M,100*(w[0]+w[1])/M,100*(f[0]+f[1])/M);}
}
