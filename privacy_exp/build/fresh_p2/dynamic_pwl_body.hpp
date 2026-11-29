#include "private_aux.hpp"
#include "prime_compare_dedup.hpp"
struct Bank {
    std::unique_ptr<PrimeCommCompare> compare;
    double load_seconds=0;
    std::vector<std::unique_ptr<sci::OTPack>> ot;
    std::vector<std::unique_ptr<PrivateMath>> math;
    Bank(sci::IOPack* io,int party,const std::string& root,int n8,int n16){
        ot.emplace_back(new sci::OTPack(io,party,false));
        math.emplace_back(new PrivateMath(party,io,ot[0].get()));
        privacy::load_bank(*ot[0],party,root,n8,n16);
        compare.reset(new PrimeCommCompare(*math[0]->aux->mill_and_eq));
    }
    std::array<uint64_t,8> retired{};
    std::array<uint64_t,8> demand()const{auto result=retired;
        for(const auto& q:ot)for(int i=0;i<8;++i)result[i]+=q->kkot[i]->counter;
        return result;}
    void stage_boundary(){}
};
struct Stat {std::string name;uint64_t sent=0,turns=0;double seconds=0;};
struct Lane {
    int rank,lo,count,all;
    sci::IOPack io;
    std::vector<std::unique_ptr<Bank>> banks;
    std::vector<Stat> stats;
    std::set<size_t> used_dbits,used_triples;
    Lane(int r,int port,int l,int n,int total):rank(r),lo(l),count(n),all(total),io(r+1,port,"127.0.0.1"){
        // A fresh, separately granted bank is installed for each packet.
    }
    template<class F> void stage(const std::string& name,F f){
        auto t=Clock::now();auto b=io.get_comm(),r=io.get_rounds();f();
        stats.push_back({name,io.get_comm()-b,io.get_rounds()-r,elapsed(t)});
    }
    void exchange(const void* own,void* peer,size_t bytes){
        if(!rank){io.io->send_data(own,bytes);io.io->recv_data(peer,bytes);}
        else {io.io->recv_data(peer,bytes);io.io->send_data(own,bytes);}
    }
    std::vector<U> b2a(const std::vector<uint8_t>& bits,const std::vector<size_t>& idx,
                       const std::vector<uint8_t>& dbb,const std::vector<U>& dba){
        for(auto i:idx)if(i>=dbb.size()||!used_dbits.insert(i).second)throw std::runtime_error("daBit replay/range");
        std::vector<uint8_t> msg((bits.size()+7)/8),peer(msg.size());
        for(size_t j=0;j<bits.size();++j)msg[j/8]|=(bits[j]^dbb[idx[j]])<<(j%8);
        exchange(msg.data(),peer.data(),msg.size());
        std::vector<U> out(bits.size());
        for(size_t j=0;j<bits.size();++j){bool e=((msg[j/8]^peer[j/8])>>(j%8))&1;
            out[j]=(e?U(-1):U(1))*dba[idx[j]]+(!rank?U(e):U(0));}
        return out;
    }
    std::vector<U> mul(const std::vector<U>& x,const std::vector<U>& y,const std::vector<size_t>& idx,
                       const std::vector<U>& triples){
        for(auto i:idx){auto p=privacy::dense_triple_index(i,all);if(3*p+2>=triples.size()||!used_triples.insert(p).second)throw std::runtime_error("triple replay/range");}
        std::vector<U> msg(2*x.size()),peer(msg.size()),out(x.size());
        for(size_t j=0;j<x.size();++j){size_t q=3*privacy::dense_triple_index(idx[j],all);msg[2*j]=x[j]-triples[q];msg[2*j+1]=y[j]-triples[q+1];}
        exchange(msg.data(),peer.data(),msg.size()*16);
        for(size_t j=0;j<x.size();++j){size_t q=3*privacy::dense_triple_index(idx[j],all);U d=msg[2*j]+peer[2*j],e=msg[2*j+1]+peer[2*j+1];
            out[j]=triples[q+2]+d*triples[q+1]+e*triples[q]+(!rank?d*e:U(0));}
        return out;
    }
    std::vector<U> trunc20(const std::vector<U>& input,Bank& bank,int start,int offset,
                           const std::vector<uint8_t>& dbb,const std::vector<U>& dba,const std::string& label,int shift=20){
        bank.stage_boundary();int n=input.size();std::vector<U> shifted=input,out(n);
        if(rank)for(auto& a:shifted)a+=U(1)<<127;
        std::vector<uint64_t> data(3*n);
        std::vector<uint8_t> cmp(3*n),eq(3*n),low_join(n),carry64(n),join(n),bits(2*n);
        const uint64_t low_mask=(1ULL<<shift)-1,mid_mask=(1ULL<<(64-shift))-1;
        for(int j=0;j<n;++j){U a=shifted[j];
            uint64_t v[3]={uint64_t(a)&low_mask,uint64_t(a)>>shift,uint64_t(a>>64)};
            if(rank){v[0]=low_mask-v[0];v[1]=mid_mask-v[1];v[2]=UINT64_MAX-v[2];}
            for(int k=0;k<3;++k)data[k*n+j]=v[k];}
        // All comparator outputs are XOR shares. The carry predicate is
        // a0 > (2^w-1)-a1, i.e. a0+a1 >= 2^w. Equality is used secretly.
        // Low and middle fields cover 64 bits exactly, for every R128 share.
#ifdef PRIME_P1_SERIAL
        stage(label+"/compare_low",[&]{bank.compare->compare_with_eq(cmp.data(),eq.data(),data.data(),n,shift,true,4);});
        stage(label+"/compare_mid",[&]{bank.compare->compare_with_eq(cmp.data()+n,eq.data()+n,data.data()+n,n,64-shift,true,4);});
        stage(label+"/compare_high",[&]{bank.compare->compare_with_eq(cmp.data()+2*n,eq.data()+2*n,data.data()+2*n,n,64,true,4);});
#else
        stage(label+"/compare_parallel",[&]{bank.compare->compare_three(
            cmp.data(),eq.data(),data.data(),n,shift);});
#endif
        stage(label+"/low_carry_AND",[&]{bank.math[0]->aux->AND(eq.data()+n,cmp.data(),low_join.data(),n);});
        for(int j=0;j<n;++j)carry64[j]=cmp[n+j]^low_join[j];
        stage(label+"/carry_AND",[&]{bank.math[0]->aux->AND(eq.data()+2*n,carry64.data(),join.data(),n);});
        std::vector<size_t> idx(2*n);
        for(int j=0;j<n;++j){bits[2*j]=cmp[j];bits[2*j+1]=cmp[2*n+j]^join[j];idx[2*j]=offset+2*(start+j);idx[2*j+1]=idx[2*j]+1;}
        std::vector<U> arith;
        stage(label+"/B2A",[&]{arith=b2a(bits,idx,dbb,dba);});
        for(int j=0;j<n;++j)out[j]=(shifted[j]>>shift)+arith[2*j]-(arith[2*j+1]<<(128-shift))-(!rank?U(1)<<(127-shift):U(0));
        return out;
    }
    void execute(const std::vector<U>& input,const std::vector<uint8_t>& dbb,const std::vector<U>& dba,
                 const std::vector<U>& triples,std::vector<U>& output,std::vector<uint8_t>& selections,
                 std::vector<U>& selected,std::vector<U>& hinges,std::vector<U>& raw_a,std::vector<U>& activation,
                 std::vector<U>& raw_y){
        for(int begin=lo,chunk=0;begin<lo+count;begin+=1024,++chunk){
            int n=std::min(1024,lo+count-begin),base=9*chunk;
            std::vector<U> diff(9*n);std::vector<uint64_t> cmp_data(18*n);
            for(int k=0;k<9;++k)for(int j=0;j<n;++j){
                U v=input[begin+j]-(!rank?U((__int128)K[k])*(U(1)<<20):U(0));diff[k*n+j]=v;
                uint64_t low=uint64_t(v),high=uint64_t(v>>64)&((1ULL<<63)-1);
                if(rank){low=UINT64_MAX-low;high=((1ULL<<63)-1)-high;}
                cmp_data[(2*k)*n+j]=low;cmp_data[(2*k+1)*n+j]=high;
            }
            std::vector<uint8_t> cmp(18*n),eq(18*n),and_x(9*n),and_y(9*n),joined(9*n),sign(9*n),lt(9*n);
            stage("signed128/limb_compares",[&]{for(int g=0;g<6;++g){banks[0]->stage_boundary();
                banks[0]->compare->compare_with_eq(cmp.data()+3*g*n,eq.data()+3*g*n,cmp_data.data()+3*g*n,3*n,64,true,4);}});
            for(int k=0;k<9;++k)for(int j=0;j<n;++j){and_x[k*n+j]=eq[(2*k+1)*n+j];and_y[k*n+j]=cmp[(2*k)*n+j];}
            banks[0]->stage_boundary();auto& aux=*banks[0]->math[0]->aux;
            stage("signed128/carry127_AND",[&]{aux.AND(and_x.data(),and_y.data(),joined.data(),9*n);});
            for(int k=0;k<9;++k)for(int j=0;j<n;++j)
                sign[k*n+j]=cmp[(2*k+1)*n+j]^joined[k*n+j]^uint8_t(diff[k*n+j]>>127);
            // Correct signed subtraction overflow, including INT128_MIN/MAX.
            std::vector<uint8_t> sx(8*n),sy(8*n),cross(8*n);int q=0;
            for(int k=0;k<9;++k)if(k!=4){for(int j=0;j<n;++j){sx[q*n+j]=sign[4*n+j];sy[q*n+j]=sign[k*n+j];}++q;}
            stage("signed128/overflow_AND",[&]{aux.AND(sx.data(),sy.data(),cross.data(),8*n);});
            q=0;for(int k=0;k<9;++k){for(int j=0;j<n;++j){uint8_t b;
                if(k==4)b=sign[k*n+j];else if(K[k]<0)b=cross[q*n+j];
                else b=sign[4*n+j]^sign[k*n+j]^cross[q*n+j];
                lt[k*n+j]=b^uint8_t(!rank);selections[k*all+begin+j]=lt[k*n+j];}if(k!=4)++q;}
            std::vector<size_t> bit_idx(9*n),fused_idx(n);
            for(int k=0;k<9;++k)for(int j=0;j<n;++j)bit_idx[k*n+j]=k*all+begin+j;
            std::vector<U> select;
            stage("selection/B2A128",[&]{select=b2a(lt,bit_idx,dbb,dba);});
            // Exact in R128: sum C*s*(x-K*F) = x*sum(C*s)-sum(C*K*F*s).
            // No truncation is moved; comparisons and all selection bits stay unchanged.
            std::vector<U> slope(n),intercept(n),gate(n),a(n),product(n),up(n);
            std::vector<size_t> final_idx(n);
            for(int j=0;j<n;++j){
                gate[j]=input[begin+j];fused_idx[j]=begin+j;
                for(int k=0;k<9;++k){
                    U s=select[k*n+j],c=U((__int128)C[k]);
                    slope[j]+=c*s;
                    intercept[j]-=c*U((__int128)K[k])*(U(1)<<20)*s;
                    selected[k*all+begin+j]=s;
                }
                up[j]=input[all+begin+j];final_idx[j]=9*all+begin+j;
            }
            stage("activation/fused_Beaver128",[&]{a=mul(gate,slope,fused_idx,triples);});
            for(int j=0;j<n;++j){a[j]+=intercept[j];raw_a[begin+j]=a[j];}
            auto act=trunc20(a,*banks[0],begin,9*all,dbb,dba,"activation/Trunc20");
            stage("output/Beaver128",[&]{product=mul(act,up,final_idx,triples);});
            auto y=trunc20(product,*banks[0],begin,11*all,dbb,dba,"output/Trunc20");
            for(int j=0;j<n;++j){activation[begin+j]=act[j];raw_y[begin+j]=product[j];output[begin+j]=y[j];}
        }
    }
};
