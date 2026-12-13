#include "app/speculative.h"
#include "tests/support/check.h"
#include <algorithm>
#include <limits>

using namespace edge0::app;

int main() {
    DraftBatch batch;
    CHECK(!batch.read({},0));
    CHECK(!batch.read({1,2,3},2));
    CHECK(!batch.read({1,2,3,4},3));
    CHECK(!batch.read({1,2,3,std::numeric_limits<float>::quiet_NaN()},2));
    CHECK(!batch.read({1,std::numeric_limits<float>::infinity(),3,4},2));
    CHECK(batch.read({1,2,2,4,3,2},3));
    CHECK(batch.choices[0]==2 && batch.choices[1]==0);
    CHECK(batch.matches({1,2,2},2));
    CHECK(!batch.matches({1,2,2},1));
    CHECK(!batch.matches({1,1,2},2));
    batch.row=1;
    CHECK(batch.matches({4,3,2},0));
    CHECK(!batch.matches({4,3},0));
    CHECK(!enable_draft(nullptr,false,0,3));
    CHECK(!enable_draft("10",false,0,3));
    CHECK(!enable_draft("1",true,0,3));
    CHECK(!enable_draft("1",false,1,3));
    CHECK(!enable_draft("1",false,0,2048));
    CHECK(enable_draft("1",false,0,2047));
    DraftPrefix prefix;
    constexpr auto width=DraftPrefix::row_bytes;
    CHECK(!prefix.append(0,{1},{}));
    CHECK(prefix.append(0,{1,2},std::vector<std::uint8_t>(2*width,7)));
    CHECK(!prefix.append(1,{3},std::vector<std::uint8_t>(width,9)));
    CHECK(prefix.append(2,{3},std::vector<std::uint8_t>(width,9)));
    CHECK(prefix.tokens==std::vector<std::int32_t>({1,2,3}));
    CHECK(prefix.previous.size()==4*width);
    CHECK(std::all_of(prefix.previous.begin(),prefix.previous.begin()+width,[](auto v){return v==0;}));
    CHECK(prefix.previous[width]==7 && prefix.previous[3*width-1]==7 && prefix.previous[3*width]==9);
    std::size_t verified=0,accepted=0;
    CHECK(verify_draft({},13,verified,accepted)==13 && verified==0 && accepted==0);
    CHECK(verify_draft(8,13,verified,accepted)==13 && verified==1 && accepted==0);
    CHECK(verify_draft(13,13,verified,accepted)==13 && verified==2 && accepted==1);
}
