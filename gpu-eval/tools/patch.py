"""对指定的 llama.cpp 版本安装 Rapid 补丁。重复执行从保存的原版生成。"""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parents[1]
def patch(file,*changes):
    path=root/'src'/file
    orig=root/'original'/file
    if not orig.exists():
        orig.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(path,orig)
    s=orig.read_text('utf-8')
    for a,b in changes:
        if s.count(a)!=1: raise RuntimeError(f'{file}: {a!r} count={s.count(a)}')
        s=s.replace(a,b)
    if s!=path.read_text('utf-8'):path.write_text(s,'utf-8',newline='\n')
dest=root/'src/src/edge0-rapid.h'
src=root/'tools/edge0-rapid.h'
if not dest.exists() or dest.read_bytes()!=src.read_bytes():shutil.copyfile(src,dest)
patch('src/llama-model.h',('struct llama_model {','struct llama_model {\n    std::shared_ptr<struct edge0_rapid> rapid;'))
inc=('#include "llama-model.h"','#include "llama-model.h"\n#include "edge0-rapid.h"')
patch('src/llama-model.cpp',inc,('    load_tensors_hadamard();','''    load_tensors_hadamard();
    const char * rapid_path = std::getenv("EDGE0_RAPID_W4");
    if (rapid_path && *rapid_path) {
        rapid=std::make_shared<edge0_rapid>();
        rapid->load(*this,rapid_path);
    }'''))
a='    // a Hadamard-folded weight reads the transformed input;'
b='    // benchmark only: the expert GEMMs use random ids, the router above is not changed'
patch('src/llama-graph.cpp',inc,(a,'''    if (model.rapid && n_tokens==1) {
        const auto & r=*model.rapid;
        auto it=r.weights.find(w);
        if (it!=r.weights.end()) {
            GGML_ASSERT(loras->empty() && ggml_nrows(cur)==1 && cur->type==GGML_TYPE_F32);
            if (!ggml_is_contiguous(cur)) cur=ggml_cont(ctx0,cur);
            auto y=ggml_mul_mat(ctx0,it->second,cur);
            if (w!=model.output) return y;
            auto head=ggml_view_1d(ctx0,cur,512,0);
            auto short_y=ggml_mul_mat(ctx0,r.coarse,head);
            return ggml_map_custom2(ctx0,y,short_y,edge0_rapid::screen,4,nullptr);
        }
    }
'''+a),(b,'''    const bool use_rapid = model.rapid && this->n_tokens==1;
    if (use_rapid) {
        GGML_ASSERT(n_expert_used==8 && n_tokens==1 && norm_w && !cparams.moe_random_routing);
        n_expert_used=(il<3 || il==39) ? 4 : (il<=34 && il%2==0 ? 2 : 3);
        selected_experts=ggml_view_2d(ctx0,selected_experts,n_expert_used,1,n_expert_used*sizeof(int32_t),0);
        weights=ggml_view_3d(ctx0,weights,1,n_expert_used,1,sizeof(float),n_expert_used*sizeof(float),0);
        weights=ggml_scale(ctx0,weights,1.08f);
    }

'''+b),('const uint32_t n_expert_used_il = hparams.n_expert_used(il);','const uint32_t n_expert_used_il = use_rapid ? uint32_t(n_expert_used) : hparams.n_expert_used(il);'))
s='ggml_vk_should_use_mmvq(ctx->device, ne01, ne11, ne10, src0->type)'
patch('ggml/src/ggml-vulkan/ggml-vulkan.cpp',(s,'(strncmp(src0->name, "rapid.", 6)==0 || '+s+')'))
