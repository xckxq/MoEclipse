// Enforced only in isolated executables; no LD_PRELOAD or remote endpoint.
#include <arpa/inet.h>
#include <cerrno>
#include <sys/socket.h>
extern "C" int __real_bind(int,const sockaddr*,socklen_t);
extern "C" int __real_connect(int,const sockaddr*,socklen_t);
bool valid(const sockaddr* a,socklen_t n,bool bind){
    if(!a||n<sizeof(sockaddr_in)||a->sa_family!=AF_INET)return false;
    auto* v=(const sockaddr_in*)a;auto ip=ntohl(v->sin_addr.s_addr);auto port=ntohs(v->sin_port);
    return port>=30000&&port<32000&&(ip==INADDR_LOOPBACK||(bind&&ip==INADDR_ANY));
}
extern "C" int __wrap_bind(int f,const sockaddr* a,socklen_t n){
    if(!valid(a,n,true)){errno=EACCES;return -1;}auto b=*(const sockaddr_in*)a;b.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    return __real_bind(f,(const sockaddr*)&b,sizeof(b));
}
extern "C" int __wrap_connect(int f,const sockaddr* a,socklen_t n){
    if(!valid(a,n,false)){errno=EACCES;return -1;}return __real_connect(f,a,n);
}
