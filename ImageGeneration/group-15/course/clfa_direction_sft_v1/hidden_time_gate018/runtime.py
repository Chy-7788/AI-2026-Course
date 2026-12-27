"""Same frozen SD2/B/maps runtime, with one G-owned hidden/time gate addition."""
from __future__ import annotations

import math

from course.clfa_direction_sft_v1.lp_spatial_condition006.runtime import Runtime as SpatialRuntime
from course.clfa_direction_sft_v1.runtime import Runtime as NativeRuntime,tensor_sha
from .adapter import GatedSpatialAdapter,GatedEncoderSpatialRoute,assert_trainable_scope,SITES
from .adapter import need,GATE_PARAMETERS,JOINT_PARAMETERS,JOINT_TENSORS


class Runtime(SpatialRuntime):
    def __init__(self,out,assets,*,load_farl=False):
        self._gate018_installed=False
        self.original_initial_trainable_hashes=None
        self.initial_gate_hashes=None
        super().__init__(out,assets,load_farl=load_farl)

    def install_trainables(self,seed=20261030,*,expected_original_hashes):
        need(not self._gate018_installed,'One fresh installation only')
        old_named=super().install_trainables(seed=seed)
        actual={n:tensor_sha(p) for n,p in old_named.items()}
        need(len(actual)==266 and actual==expected_original_hashes,'Fresh original266 must exactly match actual016 initialization')
        old_route=self.spatial_route
        adapter=GatedSpatialAdapter(old_route.adapter)
        unet=self.model.model.diffusion_model
        # Replace only the module container; retain every original Parameter.
        unet.add_module('lp_spatial_condition006',adapter)
        route=GatedEncoderSpatialRoute(unet,adapter,native_lora=old_route.native_lora)
        named={'spatial.'+n:p for n,p in adapter.named_parameters()}
        named.update({n:p for n,p in old_named.items() if n.startswith('lora_native.')})
        need(all(named[n] is p for n,p in old_named.items()),'Original266 Parameter objects must survive unchanged')
        self.spatial_route=route;self.trainables=named;self._gate018_installed=True
        self.original_initial_trainable_hashes=actual
        self.initial_gate_hashes={n:tensor_sha(p) for n,p in named.items() if n.startswith('spatial.gates.')}
        self.model.eval();self.check_frozen()
        need({n:tensor_sha(named[n]) for n in old_named}==expected_original_hashes,'Gate registration changed original initialization')
        route.installation=dict(old_route.installation,hidden_time_gate018=True,original_tensors=266,
            new_gate_tensors=12,new_gate_parameters=GATE_PARAMETERS,joint_tensors=JOINT_TENSORS,
            joint_parameters=JOINT_PARAMETERS,gate_initialization='exact all-zero parameters, no RNG draw',
            initial_gate_gradient_zero_when_R_zero_is_expected=True,
            original_initial_trainable_hashes=actual,initial_gate_hashes=self.initial_gate_hashes)
        return named

    def check_frozen(self):
        if not getattr(self,'_gate018_installed',False):return super().check_frozen()
        NativeRuntime.check_frozen(self)
        named=self.trainables;unet=self.model.model.diffusion_model
        assert_trainable_scope(unet,named)
        need({id(p) for p in self.model.parameters() if p.requires_grad}=={id(p) for p in named.values()}
             and all(not m.training for m in self.model.modules()),'Only exact278 G tensors train; all modules remain eval')
        need(self.farl is None and self.attributes is None,'No FaRL/E63 or new E loaded')

    def _verify_traces(self,traces,hashes,*,batch,repetitions,weights_on):
        super()._verify_traces(traces,hashes,batch=batch,repetitions=repetitions,weights_on=weights_on)
        expected=list(SITES)*repetitions if weights_on else []
        for row,(scale,_,_) in zip(traces,expected):
            need(row.get('hidden_time_gate018') is True and row.get('explicit_checkpoint_time_embedding') is True
                 and row.get('gate_uses_actual_native') is True and row.get('gate_uses_actual_time_embedding') is True
                 and row.get('actual_time_embedding_shape')==[batch,1280]
                 and row.get('gate_shape')==[batch,1,scale,scale]
                 and bool(row.get('actual_time_embedding_sha256'))
                 and all(math.isfinite(row[key]) for key in
                    ('actual_gate_min','actual_gate_max','actual_gate_RMS','actual_gate_max_abs'))
                 and row['actual_gate_min']<=row['actual_gate_max'],
                 'Actual native hidden/time embedding must enter each gate explicitly')

    def sample(self,prepared_B,maps,seed=0,*,weights_on=True):
        result=super().sample(prepared_B,maps,seed=seed,weights_on=weights_on)
        result['audit'].update(hidden_time_gate018=True,new_gate_tensors=12,new_gate_parameters=8644,
            joint_trainable_tensors=278,joint_trainable_parameters=966884)
        return result
