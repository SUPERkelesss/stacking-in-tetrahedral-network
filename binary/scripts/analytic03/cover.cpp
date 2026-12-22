// Rule 03. Check the local continuation inequality and sum single contours.
// All weight calculations use integer binary logarithms with unit 2^-16.
#include <algorithm>
#ifdef NDEBUG
#error "Run certificate generation with assertions enabled."
#endif
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <cstdlib>
#include <vector>
#include <omp.h>
using namespace std;
using U = uint64_t;
constexpr int M=65536, limit=124, W=2*limit+13, N=W*W, origin=N/2;
constexpr int d[4]={-1,-W,1,W}, diagonal[4]={-1-W,1-W,1+W,W-1};
constexpr int pw[4]={1,5,25,125};
constexpr int records=-27*M, group=64, maxbin=128*M/group;
// Order sites by (x+y,y), using row order only for ties of local discounts.
inline int site_key(int p){return (p%W+p/W)*W+p/W;}
int g,price[6][625],val[625][4],code[625],priority[625];
int pairlog[4][256][256],leg[4][5][625][4],face[4][625][4];
bool wanted[625][625];
U rpow[4096];
int zeros[625];
int cutoff,depth,bounds[9][9];
int reverse_word(int x){return ((x&3)<<6)|((x&12)<<2)|((x&48)>>2)|((x&192)>>6);}

void init(const char *name){
    ifstream in(name);
    in>>g;
    for(U &x:rpow)in>>x;
    for(auto &a:price)for(int &v:a)in>>v;
    for(int j=0;j<256;j++)for(int k=0;k<256;k++){
        int a;in>>a;assert(-2000000<a&&a<=0);
        int x=reverse_word(k),y=reverse_word(j);
        pairlog[2][j][k]=pairlog[0][k][j]=pairlog[3][x][y]=pairlog[1][y][x]=a;
    }
    for(auto &row:bounds)for(int &v:row){in>>v;assert(-2000000<v&&v<=0);}
    assert(in&&-M*5<g&&g<0);
    for(int j=0;j<625;j++){
        int a=0,b=0,mask=0,z=0;bool same=true;
        for(int i=0;i<4;i++){
            int v=val[j][i]=j/pw[i]%5;
            zeros[j]+=v==2;a+=v==1;b+=v>1;mask|=(v==1)<<i;
            if(v)z+=(v-1)<<(2*i);
            for(int k=0;k<i;k++)if(v>1&&val[j][k]>1&&v!=val[j][k])same=false;
            if(!val[j][i])for(int t=0;t<4;t++){
                int h=j+(t+1)*pw[i];
                for(int u=0;u<5;u++)
                    leg[i^2][u][j][t]=price[u][h]-price[u][j]+((u>=2&&t>0&&u!=t+1)?g:0);
                face[i^2][j][t]=price[5][h]-price[5][j];
            }
        }
        code[j]=(a+b==4?z:0);
        bool can=b||((mask&3)==3)||((mask&12)==12);
        priority[j]=10*a+b;
        for(int k=0;k<625;k++){
            bool yes=a||!same;
            for(int i=0;i<4;i++){
                int v=k/pw[i]%5,x=val[j][i],y=val[j][(i+1)%4];
                yes|=v==1||(v>=2&&((x>=2&&v!=x)||(y>=2&&v!=y)));
            }
            wanted[j][k]=can&&yes;
        }
    }
}

inline U bound_power(int x){
    assert(x<=0);
    int j=x/16;
    int b=(-j+4095)/4096;
    assert(b<63);
    return (rpow[j+4096*b]+(U(1)<<b)-1)>>b;
}

// Quotient by common colour permutations and use separate maxima for
// the four readings on any remaining box of distance-two symbols.
void local(){
    U count=0,top=0,patterns=0;
    for(int j=0;j<625;j++)for(int k=0;k<625;k++){
        if(!wanted[j][k])continue;
        int *t=val[j],*s=val[k],p=priority[j],base[4],ax[4],di[4];
        bool skip=false;
        int col=1;
        for(int u:{j,k})for(int x:val[u]){
            if(x>col+1)skip=true;
            col=max(col,x);
        }
        if(skip)continue;

        for(int y=0;y<4;y++)base[y]=price[y+1][j]-price[0][j];
        for(int i=0;i<4;i++){
            int a=(i+1)%4,b=(i+3)%4;
            ax[i]=s[i]*pw[a]+s[b]*pw[b];
            di[i]=t[i]*pw[b]+t[a]*pw[a];
            int a0=t[i]*pw[b]+t[a]*pw[i^2];
            if(!s[i]&&wanted[a0][0]&&priority[a0]>p)skip=true;
            int r=di[i]+s[i]*pw[i];
            for(int y=0;y<4;y++)base[y]+=face[i][r][y];
        }
        if(skip)continue;
        int options[4][5][4],n[4]={},suffix[5][4]={};
        for(int i=3;i>=0;i--){
            for(int h=0;h<5;h++){
                int m=ax[i]+h*pw[i];
                if(!t[i]&&wanted[m][0]&&priority[m]>p)continue;
                auto a=leg[i][t[i]][m];
                for(int y=0;y<4;y++)options[i][n[i]][y]=a[y];
                n[i]++;
            }
            if(!n[i]){skip=true;break;}
            for(int y=0;y<4;y++){
                int a=options[i][0][y];
                for(int z=1;z<n[i];z++)a=max(a,options[i][z][y]);
                suffix[i][y]=suffix[i+1][y]+a;
            }
        }
        if(skip)continue;
        patterns++;
        auto check=[&](auto &&self, int i, const int *e)->void{
            U r=0;
            for(int y=0;y<4;y++)r+=bound_power(e[y]+suffix[i][y]);
            if(r<(U(1)<<32)){
                top=max(r,top);count++;
                return;
            }
            assert(i<4);
            for(int z=0;z<n[i];z++){
                int u[4];
                for(int y=0;y<4;y++)u[y]=e[y]+options[i][z][y];
                self(self,i+1,u);
            }
        };
        check(check,0,base);
    }
    cout<<"local "<<patterns<<" "<<count<<" "<<top<<"\n";
}

struct Record{
    int weight;
    vector<array<int,3>> cells;
    bool operator<(const Record&r)const{
        return weight==r.weight?cells<r.cells:weight>r.weight;
    }
};
inline void add_count(U &a,U b){assert(a<=UINT64_MAX-b);a+=b;}
struct Totals{
    U nodes=0,bins[2][maxbin+1]{};
    vector<Record> list;
    void merge(Totals &q){
        add_count(nodes,q.nodes);
        for(int i=0;i<2;i++)for(int j=0;j<=maxbin;j++)add_count(bins[i][j],q.bins[i][j]);
        list.insert(list.end(),q.list.begin(),q.list.end());
    }
    void show(){
        cout<<"nodes "<<nodes<<" records "<<list.size()<<"\n";
        for(int j=0;j<=maxbin;j++)if(bins[0][j]||bins[1][j])
            cout<<"b "<<j<<" "<<bins[0][j]<<" "<<bins[1][j]<<"\n";
        sort(list.begin(),list.end());
        for(const auto&r:list){
            cout<<"p "<<r.weight;
            for(auto t:r.cells)cout<<" "<<t[0]<<","<<t[1]<<","<<t[2];
            cout<<"\n";
        }
    }
};

int partial[4][625][625];
// On a pair of adjacent R, take the weakest discount over all
// completions of the two neighbour words separately.
void partial_prices(){
    for(int i=0;i<4;i++)
    for(int a=624;a>=0;a--)for(int b=624;b>=0;b--){
        int j=0,k=0;
        while(j<4&&val[a][j])j++;
        while(k<4&&val[b][k])k++;
        int z=-2000001;
        if(j<4){
            for(int t=1;t<=4;t++)z=max(z,partial[i][a+t*pw[j]][b]);
        }else if(k<4){
            for(int t=1;t<=4;t++)z=max(z,partial[i][a][b+t*pw[k]]);
        }else z=pairlog[i][code[a]][code[b]];
        partial[i][a][b]=z;
    }
}

struct Old {int site,partner,weight;};
struct Search{
    Totals out;
    int s[N]{},b[N]{},f[N]{},mate[N]{},paid[N]{};
    bool listed[N]{};
    int queue[8*limit+2],done[limit+2];
    Old history[20*limit+6];
    int pos=0;
    Search(){
        for(int p=0;p<N;p++)if(site_key(p)<site_key(origin))s[p]=2;
        for(int p=2*W;p<N-2*W;p++)for(int i=0;i<4;i++){
            b[p]+=pw[i]*s[p+d[i]];
            f[p]+=pw[i]*s[p+diagonal[i]];
        }
        queue[0]=origin;
    }
    void set_edge(int p,int q,int a){
        assert(pos<20*limit+6);
        history[pos++]={p,mate[p],paid[p]};
        mate[p]=q;paid[p]=a;
    }
    void improve(int p,int &z){
        if(s[p]!=1)return;
        int gain=0,add=0,site=0;
        for(int i=0;i<4;i++){
            int q=p+d[i];
            if(s[q]!=1)continue;
            int v=partial[i][b[p]][b[q]];
            int h=v-paid[p]-(q==mate[p]?0:paid[q]);
            if(h<gain)gain=h,add=v,site=q;
        }
        if(site){
            if(mate[site]!=p){
                if(mate[p])set_edge(mate[p],0,0);
                if(mate[site])set_edge(mate[site],0,0);
            }
            set_edge(site,p,add);set_edge(p,site,add);z+=gain;
        }
    }
    void maybe(int p,int &n){
        if(!s[p]&&!listed[p]&&wanted[b[p]][f[p]]){assert(n<8*limit+2);queue[n++]=p;listed[p]=true;}
    }
    // A corner has no incoming edges, or no outgoing edges after
    // reflection.  Charge every displaced matching edge exactly once.
    bool used[N]{};
    int charge(int h){
        return used[mate[h]]?0:paid[h];
    }
    int take(int m){
        // At most four sites on each arm. Code 2j is an open run of j
        // sites. Code 2j-1 caps the last site in the axial direction.
        constexpr int c=4;
        int best=0,save=0,x=0,y=0;
        for(int i=0;i<m;i++){
            int p=done[i];
            if(s[p]!=1||used[p])continue;
            int rev=b[p]==(1+5+50+250);
            if(!(rev||b[p]==(2+10+25+125)))continue;
            int a[2]={},cost[2][c+1]={};
            for(int j=0;j<2;j++){
                int delta=rev?(j?-1:-W):(j?W:1);
                int mid=156+(rev?(j?125:25):(j?1:5));
                int tip=mid+(rev?(j?1:5):(j?125:25));
                for(int k=1;k<=c;k++){
                    int h=p+k*delta;
                    if(used[h]||(b[h]!=mid&&b[h]!=tip))break;
                    cost[j][k]=cost[j][k-1]+(mate[h]==h-delta?0:charge(h));
                    a[j]=2*k-(b[h]==tip);
                    if(b[h]==tip)break;
                }
            }
            for(int r=a[0];r>=0;r-=2-(r%2))for(int h=a[1];h>=0;h-=2-(h%2)){
                int loss=charge(p)+cost[0][(r+1)/2]+cost[1][(h+1)/2];
                if(bounds[r][h]-loss<best){
                    best=bounds[r][h]-loss;
                    save=p;x=(r+1)/2;y=(h+1)/2;
                }
            }
        }
        if(best){
            bool rev=b[save]==306;
            used[save]=true;
            for(int i=1;i<=x;i++)used[save+i*(rev?-W:1)]=true;
            for(int i=1;i<=y;i++)used[save+i*(rev?-1:W)]=true;
        }
        return best;
    }
    int corner(int m){
        int z=0;
        while(int gain=take(m))z+=gain;
        if(z)for(int i=0;i<m;i++)used[done[i]]=false;
        return z;
    }
    void changes(int p,int z,int w[4]){
        for(int t=0;t<4;t++)w[t]=z+price[t+1][b[p]]-price[0][b[p]];
        for(int i=0;i<4;i++){
            int u=p+d[i],v=p+d[(i+1)%4];
            int j=s[u]*pw[(i+3)%4]+s[p+diagonal[i]]*pw[i]+s[v]*pw[(i+1)%4];
            auto a=leg[i][s[u]][b[u]],c=face[i][j];
            for(int t=0;t<4;t++)w[t]+=a[t]+c[t];
        }
    }
    // Price a single extra split without changing existing discounts.
    // Ratios use units 2^-32 and are capped at one.
    U ratio(int p){
        int w[4];changes(p,0,w);
        bool a=zeros[b[p]]>=3, y=forced(p); U r=0;
        for(int t=0;t<4;t++){
            if(t==1?y:a)continue;
            if(w[t]>0)return U(1)<<32;
            r+=bound_power(w[t]);
        }
        return min(r,U(1)<<32);
    }
    // Any selected two sites are at Manhattan distance at least three,
    // so their site and face price changes involve disjoint factors.
    void stop(int n,int z,int bin){
        int q=(-z)/group;
        assert(z<=0&&q<=maxbin);
        U cap=U(1)<<32;
        pair<U,int> items[8*limit+2];
        int m=0;
        for(int i=0;i<n;i++){
            int p=queue[i];U r=ratio(p);
            if(r<cap)items[m++]={r,p};
        }
        sort(items,items+m);
        int sites[8*limit+2],cnt=0;
        U cost=cap;
        for(int i=0;i<m;i++){
            auto [r,p]=items[i];
            if(used[p])continue;
            bool skip=false;for(int j:d)skip|=used[p+j];
            if(skip)continue;
            // r < cap, hence even the rounding offset fits in uint64_t.
            cost=(cost*r+cap-1)>>32;
            sites[cnt++]=p;
            used[p]=true;for(int j:d)used[p+j]=true;
        }
        for(int i=0;i<cnt;i++){
            int p=sites[i];
            used[p]=false;for(int j:d)used[p+j]=false;
        }
        add_count(out.bins[bin][q],cost);
    }
    // The analytic cancellation has already paid for all deviations
    // with three exterior neighbours. Two known zeros therefore force
    // both remaining neighbours to be deviations.
    bool forced(int p){
        for(int u:d){
            if(s[p+u]&&s[p+u]!=2&&zeros[b[p+u]]>=2)return true;
        }
        return false;
    }
    void go(int m,int n,int z,bool first,int task){
        if(m>=split||!task)add_count(out.nodes,1);
        if(!n||z<=cutoff||m==depth){
            if(m<split&&task)return;
            assert(!n||z<=cutoff); // no depth tail
            z+=corner(m);
            if(!n&&z>=records){
                Record r{z,{}};
                for(int i=0;i<m;i++){
                    int p=done[i];
                    if(s[p]==2)continue;
                    for(int h:d)assert(s[p+h]); // all four neighbours known
                    r.cells.push_back({p%W-origin%W,p/W-origin/W,s[p]});
                }
                out.list.push_back(move(r));
            }else stop(n,z,n!=0);
            return;
        }
        int k=0;
        for(int i=1;i<n;i++)if(site_key(queue[i])<site_key(queue[k]))k=i;
        int p=queue[k];queue[k]=queue[--n];
        int w[4];changes(p,z,w);
        if(!m)assert(w[0]==-329564&&w[2]==-724954&&w[3]==w[2]);
        bool ext=zeros[b[p]]>=3,dev=forced(p);
        for(int r=1;r<=(first?3:4);r++){
            if((!m||dev)&&r==2)continue;
            if(ext&&r!=2)continue;
            if(m<split&&r!=1+(task&3))continue;
            s[p]=r;done[m]=p;
            for(int i=0;i<4;i++){
                b[p+d[i]]+=r*pw[i^2];
                f[p+diagonal[i]]+=r*pw[i^2];
            }
            int l=n,u=pos,y=w[r-1]+(first&&r==3?M:0);
            improve(p,y);
            for(int i=0;i<4;i++)improve(p+d[i],y);
            for(int i=0;i<4;i++){
                maybe(p+d[i],l);maybe(p+diagonal[i],l);
            }
            go(m+1,l,y,first&&r!=3,task>>2);
            while(l>n)listed[queue[--l]]=false;
            while(pos>u){
                Old a=history[--pos];mate[a.site]=a.partner;paid[a.site]=a.weight;
            }
            for(int i=0;i<4;i++){
                b[p+d[i]]-=r*pw[i^2];
                f[p+diagonal[i]]-=r*pw[i^2];
            }
            s[p]=0;
        }
        queue[n]=queue[k];queue[k]=p;
    }
    static constexpr int split=7;
};
int main(int argc,char**argv){
    if(argc!=5)return 1;
    init(argv[1]);local();partial_prices();
    depth=atoi(argv[2]);cutoff=-M*atoi(argv[3]);int threads=atoi(argv[4]);
    assert(depth>Search::split&&depth<=limit&&cutoff<=records&&cutoff>=-80*M&&threads>0);
    cout<<"run "<<depth<<" "<<cutoff<<"\n"<<flush;
    auto all=make_unique<Totals>();
    #pragma omp parallel num_threads(threads)
    {
        auto q=make_unique<Search>();
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<(1<<(2*Search::split));i++)q->go(0,1,0,true,i);
        #pragma omp critical
        all->merge(q->out);
    }
    all->show();
}
