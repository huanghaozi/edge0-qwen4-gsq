// Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
#pragma once
#include "model/adapter.h"
#include "models/api/compute.h"
#include <memory>
namespace edge0::models { struct DraftState; }
namespace edge0::app {
using DraftState = std::shared_ptr<models::DraftState>;
exec::Status draft_snapshot(session::StateStore& states, bool restore);
using DraftFunction = Result<std::int32_t> (*)(model::LoadedModel&, exec::Budget&,
    const std::vector<std::int32_t>&, const std::vector<std::uint8_t>&, DraftState&);
DraftFunction compiled_draft(const model::Adapter* adapter);
struct CompiledModel {
    const model::Adapter* adapter;
    const models::ModelCompute* compute;
};
std::vector<CompiledModel> compiled_models();
model::AdapterRegistry compiled_adapters();
Result<CompiledModel> select_compiled(const model::Catalog& catalog);
model::ModelOptions apply_reference_values(const std::vector<model::ConfigurationItem>& items,
    model::ModelOptions options);
}
