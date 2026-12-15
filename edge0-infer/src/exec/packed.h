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
    };
    std::vector<std::shared_ptr<File>> files;
    std::map<std::string, Matrix> spans;
    static void run(ggml_tensor*,int,int,void*);
public:
    void load(const std::string& path,const std::string& base_sha,Budget& budget);
    ggml_tensor* apply(ggml_context*,const std::string&,ggml_tensor*,ggml_tensor*,const ggml_tensor*);
};
}
