#pragma once
#include "exec/budget.h"
#include "ggml.h"
#include <map>
#include <string>
namespace edge0::exec {
class Packed {
    struct File;
    struct Matrix {
        const unsigned char *base;
        int k,m,n,prime;
        size_t stride;
        int coarse=0;  // W4 prefix blocks, 0 for full W4, -1 for Q8 router
        Budget::Ticket ticket;
        std::vector<unsigned char> data;
    };
    std::vector<std::shared_ptr<File>> files;
    std::map<std::string, Matrix> spans;
    std::unique_ptr<Budget> budget_;
    bool route8=false, rapid_=false, inplace_=false;
    static void run(ggml_tensor*,int,int,void*);
public:
    bool inplace() const { return inplace_; }
    bool rapid() const { return rapid_; }
    void load(const std::string& path,const std::string& base_sha,Budget& budget);
    ggml_tensor* apply(ggml_context*,const std::string&,ggml_tensor*,ggml_tensor*,const ggml_tensor*);
};
}
