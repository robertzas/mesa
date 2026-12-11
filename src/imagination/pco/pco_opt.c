/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_opt.c
 *
 * \brief PCO optimization passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

/** Source use. */
struct pco_use {
   pco_instr *instr;
   pco_ref *psrc;
};

/** Shared optimization context. */
struct pco_opt_ctx {
   void *mem_ctx;
   struct util_dynarray mods;
};

/**
 * \brief Prepares modifiers and their users for propagation.
 *
 * Instructions with commutative sources may use a modifier in the source which
 * can't have said modifier applied to it, e.g. fadd can have {abs,neg,flr} set
 * in src0, but src1 only supports abs.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_prep_mods(pco_shader *shader,
                                     struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_init(&ctx->mods, ctx->mem_ctx);

   /* TODO: support for more modifiers/ops. */
   /* TODO: support cases where > 1 modifier can be applied (e.g. .abs.neg),
    * and where modifiers might need to be applied on more than one source.
    */
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (mod, func) {
         if (mod->op != PCO_OP_FNEG && mod->op != PCO_OP_FABS &&
             mod->op != PCO_OP_FFLR)
            continue;

         pco_foreach_instr_in_func_from (instr, mod) {
            if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL)
               continue;

            pco_ref *match_src = NULL;
            pco_ref *other_src = NULL;
            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_ssa(*psrc) || psrc->val != mod->dest[0].val)
                  other_src = psrc;
               else
                  match_src = psrc;
            }

            /* Instruction doesn't use the mod. */
            if (!match_src)
               continue;

            /* Mod used in *both* sources; swapping would do nothing. */
            if (!other_src)
               continue;

            unsigned match_src_index = match_src - instr->src;
            unsigned other_src_index = other_src - instr->src;

            bool match_has_mod = false;
            bool other_has_mod = false;

            switch (mod->op) {
            case PCO_OP_FNEG:
               match_has_mod = pco_instr_src_has_neg(instr, match_src_index);
               other_has_mod = pco_instr_src_has_neg(instr, other_src_index);
               break;

            case PCO_OP_FABS:
               match_has_mod = pco_instr_src_has_abs(instr, match_src_index);
               other_has_mod = pco_instr_src_has_abs(instr, other_src_index);
               break;

            case PCO_OP_FFLR:
               match_has_mod = pco_instr_src_has_flr(instr, match_src_index);
               other_has_mod = pco_instr_src_has_flr(instr, other_src_index);
               break;

            default:
               UNREACHABLE("");
            }

            /* Source can already have the mod set. */
            if (match_has_mod)
               continue;

            /* Other source can't have the mod set either. */
            if (!other_has_mod)
               continue;

            /* Swap the sources. */
            pco_ref tmp = *match_src;
            *match_src = *other_src;
            *other_src = tmp;

            progress = true;
         }

         /* Rewrite the mod op to a mov. */
         pco_ref src = mod->src[0];
         switch (mod->op) {
         case PCO_OP_FNEG:
            src = pco_ref_neg(src);
            break;

         case PCO_OP_FABS:
            src = pco_ref_abs(src);
            break;

         case PCO_OP_FFLR:
            src = pco_ref_flr(src);
            break;

         default:
            UNREACHABLE("");
         }

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mod));
         pco_instr *mov = pco_mov(&b, mod->dest[0], src);
         util_dynarray_append(&ctx->mods, mov);
         pco_instr_delete(mod);

         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Lowers modifiers to hardware instructions.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_lower_mods(pco_shader *shader,
                                      struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_foreach (&ctx->mods, pco_instr *, pmod) {
      pco_instr *mod = *pmod;

      pco_builder b =
         pco_builder_create(mod->parent_func, pco_cursor_before_instr(mod));

      if (mod->src[0].flr)
         pco_fadd(&b, mod->dest[0], mod->src[0], pco_nzero);
      else
         pco_mbyp(&b, mod->dest[0], mod->src[0]);

      pco_instr_delete(mod);

      progress = true;
   }

   return progress;
}

/**
 * \brief Checks if an instruction can be back-propagated.
 *
 * \param[in] to Instruction being back-propagated to.
 * \param[in] from Instruction being back-propagated from.
 * \return True if from can be back-propagated.
 */
static inline bool can_back_prop_instr(const pco_instr *to,
                                       const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Ensure any op mods set in from can also be set in to. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod) &&
          !pco_instr_has_mod(to, mod))
         return false;
   }

   return true;
}

/**
 * \brief Transfers any op mods that have been set.
 *
 * \param[in] to Instruction receiving the op mods.
 * \param[in] from Instruction providing the op mods.
 */
static inline void xfer_set_op_mods(pco_instr *to, const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Transfer set op mods. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod)) {
         assert(pco_instr_has_mod(to, mod));
         pco_instr_set_mod(to, mod, pco_instr_get_mod(from, mod));
      }
   }
}

/**
 * \brief Tries to back-propagate an instruction.
 *
 * \param[in] uses Global list of uses.
 * \param[in] instr Instruction to try and back-propagate.
 * \return True if back-propagation was successful.
 */
static inline bool try_back_prop_instr(struct pco_use *uses, pco_instr *instr)
{
   pco_ref *pdest_to = &instr->dest[0];
   bool jt_f16sop =
      instr->op == PCO_OP_F16SOP && pco_ref_is_null(instr->dest[1]);
   if ((instr->num_dests != 1 && !jt_f16sop) || !pco_ref_is_ssa(*pdest_to))
      return false;

   struct pco_use *use = &uses[pdest_to->val];
   if (!use->instr)
      return false;

   /* TODO: allow propagating instructions which can have their dest/op
    * modifiers set to perform the same operations as use source modifiers.
    *
    * Make sure to check in can_back_prop_instr when implementing this.
    * We're fine for now since mov has no settable dest mods.
    */
   if (use->instr->op != PCO_OP_MOV || pco_ref_has_mods_set(*use->psrc))
      return false;

   if (!can_back_prop_instr(instr, use->instr))
      return false;

   pco_ref *pdest_from = &use->instr->dest[0];

   if (pco_ref_is_idx_reg(*pdest_from))
      return false;

   if (pco_ref_is_reg(*pdest_from) &&
       pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_PIXOUT) {
      if (!debug_parse_bool_option(os_get_option_cached("PCO_JT_PIXOUT_PROP"),
                                   true))
         return false;

      if (instr->op != PCO_OP_PCK && instr->op != PCO_OP_FADD &&
          instr->op != PCO_OP_FMUL && instr->op != PCO_OP_FMAD &&
          instr->op != PCO_OP_F16SOP)
         return false;

      bool has_isp_fb = false;

      pco_foreach_instr_in_func_from_rev (rev_instr, use->instr) {
         if (rev_instr == instr)
            break;

         if (rev_instr->op == PCO_OP_ALPHAF || rev_instr->op == PCO_OP_DEPTHF) {
            has_isp_fb = true;
            break;
         }
      }

      if (has_isp_fb)
         return false;

      /* Don't move pixout regs into instructions that already use them. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_reg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT) {
            return false;
         }
      }
   }

   assert(pco_ref_get_bits(*pdest_from) == pco_ref_get_bits(*pdest_to));
   assert(pco_ref_get_chans(*pdest_from) == pco_ref_get_chans(*pdest_to));
   assert(!pco_ref_has_mods_set(*pdest_from) &&
          !pco_ref_has_mods_set(*pdest_to));

   /* Propagate the destination and the set op mods. */
   /* TODO: types? */
   *pdest_to = *pdest_from;
   xfer_set_op_mods(instr, use->instr);
   pco_instr_delete(use->instr);

   return true;
}

/**
 * \brief Instruction back-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any back-propagations were performed.
 */
static inline bool pco_opt_back_prop(pco_shader *shader)
{
   bool progress = false;
   struct pco_use *uses;
   BITSET_WORD *multi_uses;

   pco_foreach_func_in_shader_rev (func, shader) {
      uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      multi_uses = rzalloc_array_size(uses,
                                      sizeof(*multi_uses),
                                      BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe_rev (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (BITSET_TEST(multi_uses, psrc->val) || uses[psrc->val].instr) {
               BITSET_SET(multi_uses, psrc->val);
               uses[psrc->val].instr = NULL;
               continue;
            }

            uses[psrc->val] = (struct pco_use){
               .instr = instr,
               .psrc = psrc,
            };
         }

         progress |= try_back_prop_instr(uses, instr);
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Checks if a source can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] from Source being forward-propagated from.
 * \return True if from can be forward-propagated.
 */
static inline bool can_fwd_prop_src(const pco_instr *to_instr,
                                    const pco_ref *to,
                                    const pco_ref *from)
{
   /* Check sizes. */
   if (pco_ref_get_bits(*from) != pco_ref_get_bits(*to))
      return false;

   if (pco_ref_get_chans(*from) != pco_ref_get_chans(*to))
      return false;

   /* See if the modifiers can be propagated. */
   unsigned to_src_index = to - to_instr->src;
   if (pco_ref_has_mods_set(*from)) {
      if (from->oneminus && !pco_instr_src_has_oneminus(to_instr, to_src_index))
         return false;
      if (from->clamp && !pco_instr_src_has_clamp(to_instr, to_src_index))
         return false;
      if (from->flr && !pco_instr_src_has_flr(to_instr, to_src_index))
         return false;
      if (from->abs && !pco_instr_src_has_abs(to_instr, to_src_index))
         return false;
      if (from->neg && !pco_instr_src_has_neg(to_instr, to_src_index))
         return false;
      if (from->elem && !pco_instr_src_has_elem(to_instr, to_src_index))
         return false;
   }

   /* TODO: Also need to consider whether the source can be represented in the
    * propagated instruction.
    *  Or, a legalize pass to insert movs; probably better since
    * feature/arch-agnostic.
    */

   if (pco_ref_is_reg(*from) &&
       pco_ref_get_reg_class(*from) == PCO_REG_CLASS_PIXOUT) {
      return false;
   }

   return true;
}

/**
 * \brief Tries to forward-propagate an instruction.
 *
 * \param[in] writes Global list of writes.
 * \param[in] instr Instruction to try and forward-propagate.
 * \return True if forward-propagation was successful.
 */
static inline bool jt_pixout_fwd_ok(pco_instr *from_instr, pco_instr *to_instr)
{
   if (!debug_parse_bool_option(os_get_option_cached("PCO_JT_PIXOUT_PROP"),
                                true))
      return false;

   if ((to_instr->op != PCO_OP_UNPCK && to_instr->op != PCO_OP_F16SOP) ||
       from_instr->parent_block != to_instr->parent_block)
      return false;

   for (pco_instr *i = pco_next_instr(from_instr); i && i != to_instr;
        i = pco_next_instr(i)) {
      if (!i || i->parent_block != to_instr->parent_block)
         return false;

      if (i->op == PCO_OP_ALPHAF || i->op == PCO_OP_DEPTHF)
         return false;

      pco_foreach_instr_dest (pdest, i) {
         if (pco_ref_is_reg(*pdest) &&
             pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_PIXOUT)
            return false;
      }
   }

   return true;
}

static inline bool try_fwd_prop_instr(pco_instr **writes, pco_instr *instr)
{
   bool progress = false;

   pco_foreach_instr_src_ssa (psrc, instr) {
      pco_instr *parent_instr = writes[psrc->val];

      if (!parent_instr || parent_instr->op != PCO_OP_MOV)
         continue;

      if (!can_fwd_prop_src(instr, psrc, &parent_instr->src[0]) &&
          !(pco_ref_is_reg(parent_instr->src[0]) &&
            pco_ref_get_reg_class(parent_instr->src[0]) ==
               PCO_REG_CLASS_PIXOUT &&
            !pco_ref_has_mods_set(parent_instr->src[0]) &&
            pco_ref_get_bits(parent_instr->src[0]) == pco_ref_get_bits(*psrc) &&
            pco_ref_get_chans(parent_instr->src[0]) ==
               pco_ref_get_chans(*psrc) &&
            jt_pixout_fwd_ok(parent_instr, instr)))
         continue;

      /* Propagate the source. */
      pco_ref repl = parent_instr->src[0];
      if (psrc->flr)
         repl = pco_ref_flr(repl);
      else if (psrc->abs)
         repl = pco_ref_abs(repl);

      repl.neg ^= psrc->neg;

      /* TODO: types? */
      *psrc = repl;

      if (pco_instr_has_olchk(parent_instr) &&
          pco_instr_get_olchk(parent_instr)) {
         assert(pco_instr_has_olchk(instr));
         pco_instr_set_olchk(instr, true);
      }

      progress = true;
   }

   return progress;
}

/**
 * \brief Instruction forward-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any forward-propagations were performed.
 */
static inline bool pco_opt_fwd_prop(pco_shader *shader)
{
   bool progress = false;
   pco_instr **writes;

   pco_foreach_func_in_shader (func, shader) {
      writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         progress |= try_fwd_prop_instr(writes, instr);
      }

      ralloc_free(writes);
   }

   return progress;
}

/**
 * \brief Tries to propagate a comp instruction referencing hw registers.
 *
 * \param[in] src Source to match for replacement.
 * \param[in] repl Replacement hw register reference.
 * \param[in] from Instruction to try and propagate from.
 * \return True if propagation was successful.
 */
static inline bool try_prop_hw_comp(pco_ref src, pco_ref repl, pco_instr *from)
{
   bool progress = false;

   pco_foreach_instr_in_func_from (instr, from) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != src.val)
            continue;

         /* Propagate the source. */
         pco_ref _repl = repl;
         if (psrc->flr)
            _repl = pco_ref_flr(_repl);
         else if (psrc->abs)
            _repl = pco_ref_abs(_repl);

         _repl.neg ^= psrc->neg;

         /* TODO: types? */
         *psrc = _repl;

         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Pass to propagate comp instructions referencing hw registers.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any hw reg propagations were performed.
 */
static inline bool pco_opt_prop_hw_comps(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_COMP)
            continue;

         pco_ref vec_src = instr->src[0];
         if (pco_ref_is_ssa(vec_src))
            continue;

         pco_ref dest = instr->dest[0];
         assert(pco_ref_is_ssa(dest));

         unsigned offset = pco_ref_get_imm(instr->src[1]);

         /* Construct a replacement scalar reference. */
         pco_ref repl = vec_src;
         repl = pco_ref_chans(repl, 1);
         repl = pco_ref_offset(repl, offset);

         progress |= try_prop_hw_comp(dest, repl, instr);

         pco_instr_delete(instr);
      }
   }

   return progress;
}

/**
 * \brief Performs shader optimizations.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
static inline bool pco_opt_fold_sat(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_instr **writes =
         rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);
      unsigned *num_uses =
         rzalloc_array_size(writes, sizeof(*num_uses), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            ++num_uses[psrc->val];
         }
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_FADD || !pco_instr_get_sat(instr))
            continue;

         pco_ref src = instr->src[0];
         if (!pco_ref_is_ssa(src) || pco_ref_has_mods_set(src) ||
             num_uses[src.val] != 1 ||
             !pco_refs_are_equal(instr->src[1], pco_zero, true)) {
            continue;
         }

         if (!pco_ref_is_ssa(instr->dest[0]) ||
             pco_ref_has_mods_set(instr->dest[0])) {
            continue;
         }

         pco_instr *def = writes[src.val];
         if (!def || def->num_dests != 1)
            continue;

         if (def->op != PCO_OP_FADD && def->op != PCO_OP_FMUL &&
             def->op != PCO_OP_FMAD) {
            continue;
         }

         if (pco_ref_has_mods_set(def->dest[0]) ||
             pco_ref_get_bits(def->dest[0]) !=
                pco_ref_get_bits(instr->dest[0]) ||
             pco_ref_get_chans(def->dest[0]) !=
                pco_ref_get_chans(instr->dest[0])) {
            continue;
         }

         def->dest[0] = instr->dest[0];
         writes[instr->dest[0].val] = def;
         pco_instr_set_sat(def, true);
         pco_instr_delete(instr);

         progress = true;
      }

      ralloc_free(writes);
   }

   return progress;
}

static inline bool pco_opt_fold_itr_sat(pco_shader *shader)
{
   if (!(debug_parse_num_option(os_get_option_cached("PCO_JT_ITRFOLD"), 3) &
         2))
      return false;

   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      void *mem_ctx = ralloc_context(NULL);
      pco_instr **writes =
         rzalloc_array_size(mem_ctx, sizeof(*writes), func->next_ssa);
      pco_instr **sat_use =
         rzalloc_array_size(mem_ctx, sizeof(*sat_use), func->next_ssa);
      unsigned *num_uses =
         rzalloc_array_size(mem_ctx, sizeof(*num_uses), func->next_ssa);
      unsigned *comp_uses =
         rzalloc_array_size(mem_ctx, sizeof(*comp_uses), func->next_ssa);
      bool *bad = rzalloc_array_size(mem_ctx, sizeof(*bad), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            ++num_uses[psrc->val];
         }

         if (instr->op == PCO_OP_FADD && pco_instr_get_sat(instr) &&
             pco_ref_is_ssa(instr->src[0]) &&
             !pco_ref_has_mods_set(instr->src[0]) &&
             pco_refs_are_equal(instr->src[1], pco_zero, true) &&
             pco_ref_is_ssa(instr->dest[0]) &&
             !pco_ref_has_mods_set(instr->dest[0])) {
            sat_use[instr->src[0].val] = instr;
         }
      }

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_COMP || !pco_ref_is_ssa(instr->src[0]))
            continue;

         unsigned v = instr->src[0].val;
         unsigned c = instr->dest[0].val;
         ++comp_uses[v];
         if (num_uses[c] != 1 || !sat_use[c] ||
             pco_ref_get_bits(sat_use[c]->dest[0]) !=
                pco_ref_get_bits(instr->dest[0]) ||
             pco_ref_get_chans(sat_use[c]->dest[0]) != 1) {
            bad[v] = true;
         }
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_COMP || !pco_ref_is_ssa(instr->src[0]))
            continue;

         unsigned v = instr->src[0].val;
         pco_instr *def = writes[v];
         if (!def || (def->op != PCO_OP_DITR && def->op != PCO_OP_DITRP) ||
             pco_instr_get_f16(def) || bad[v] || !num_uses[v] ||
             num_uses[v] != comp_uses[v] ||
             pco_ref_get_bits(def->dest[0]) != 32) {
            continue;
         }

         pco_instr_set_sat(def, true);

         pco_instr *fsat = sat_use[instr->dest[0].val];
         instr->dest[0] = fsat->dest[0];
         pco_instr_delete(fsat);

         progress = true;
      }

      ralloc_free(mem_ctx);
   }

   return progress;
}

static inline bool fmul_pck_src(pco_instr **writes,
                                unsigned *num_uses,
                                pco_ref s,
                                unsigned i,
                                pco_ref *x,
                                pco_ref *k)
{
   pco_instr *mul = pco_ref_is_ssa(s) ? writes[s.val] : NULL;
   if (!mul || mul->op != PCO_OP_FMUL || num_uses[s.val] != 1 ||
       pco_ref_has_mods_set(s) || pco_instr_get_sat(mul) ||
       pco_ref_has_mods_set(mul->src[0]) ||
       pco_ref_has_mods_set(mul->src[1]) ||
       pco_ref_has_mods_set(mul->dest[0]) ||
       pco_ref_get_chans(mul->dest[0]) != 1 ||
       pco_instr_get_exec_cnd(mul) != PCO_EXEC_CND_E1_ZX) {
      return false;
   }

   for (unsigned o = 0; o < 2; ++o) {
      pco_ref a = mul->src[o];
      pco_ref b = mul->src[!o];
      pco_instr *comp = pco_ref_is_ssa(a) ? writes[a.val] : NULL;
      if (!comp || comp->op != PCO_OP_COMP ||
          !pco_ref_is_ssa(comp->src[0]) ||
          pco_ref_has_mods_set(comp->src[0]) ||
          pco_ref_get_imm(comp->src[1]) != i ||
          pco_ref_get_chans(b) != 1 || pco_ref_get_bits(b) != 32) {
         continue;
      }

      if (i && !pco_refs_are_equal(*x, comp->src[0], true))
         continue;

      if (!pco_ref_is_hwreg(b)) {
         pco_instr *c = pco_ref_is_ssa(b) ? writes[b.val] : NULL;
         pco_instr *m = c && c->op == PCO_OP_COMP && pco_ref_is_ssa(c->src[0])
                           ? writes[c->src[0].val]
                           : NULL;
         if (!m || m->op != PCO_OP_MOV || !pco_ref_is_hwreg(m->src[0]) ||
             pco_ref_has_mods_set(m->src[0]) ||
             pco_ref_get_chans(m->src[0]) != pco_ref_get_chans(m->dest[0])) {
            continue;
         }

         b = pco_ref_offset(pco_ref_chans(m->src[0], 1),
                            pco_ref_get_imm(c->src[1]));
      }

      if (pco_ref_is_idx_reg(b))
         continue;

      if (!i) {
         *x = comp->src[0];
         *k = b;
         return true;
      }

      if (pco_ref_get_reg_class(b) == pco_ref_get_reg_class(*k) &&
          pco_ref_get_reg_index(b) == pco_ref_get_reg_index(*k) + i) {
         return true;
      }
   }

   return false;
}

static inline bool pco_opt_fold_fmul_pck(pco_shader *shader)
{
   if (!debug_parse_bool_option(os_get_option_cached("PCO_JT_FMULPCK"), true))
      return false;

   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      void *mem_ctx = ralloc_context(NULL);
      pco_instr **writes =
         rzalloc_array_size(mem_ctx, sizeof(*writes), func->next_ssa);
      unsigned *num_uses =
         rzalloc_array_size(mem_ctx, sizeof(*num_uses), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            ++num_uses[psrc->val];
         }
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_PCK)
            continue;

         unsigned rpt = pco_instr_get_rpt(instr);
         pco_ref v = instr->src[0];
         if (rpt < 2 || !pco_ref_is_ssa(v) || pco_ref_has_mods_set(v) ||
             num_uses[v.val] != 1 || pco_ref_get_chans(v) != rpt) {
            continue;
         }

         pco_instr *vec = writes[v.val];
         if (!vec || vec->op != PCO_OP_VEC || vec->num_srcs != rpt)
            continue;

         pco_ref x = pco_ref_null();
         pco_ref k = pco_ref_null();
         bool ok = true;
         for (unsigned i = 0; i < rpt && ok; ++i)
            ok = fmul_pck_src(writes, num_uses, vec->src[i], i, &x, &k);

         if (!ok || pco_ref_get_chans(x) != rpt || pco_ref_get_bits(x) != 32)
            continue;

         k = pco_ref_chans(k, rpt);

         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));
         pco_instr *fused = pco_fmul_pck(&b, instr->dest[0], k, x);
         xfer_set_op_mods(fused, instr);
         pco_instr_delete(instr);

         progress = true;
      }

      ralloc_free(mem_ctx);
   }

   return progress;
}

static bool jt_opt_vec_of_comps(pco_shader *shader)
{
   if (!debug_parse_bool_option(os_get_option_cached("PCO_JT_VEC_ALIAS"), true))
      return false;

   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_instr **writes =
         rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);
      pco_ref *repl = rzalloc_array_size(NULL, sizeof(*repl), func->next_ssa);
      bool *has_repl = rzalloc_array_size(NULL, sizeof(*has_repl), func->next_ssa);
      bool any = false;

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         if (instr->op != PCO_OP_VEC || !pco_ref_is_ssa(instr->dest[0]))
            continue;

         pco_ref base = pco_ref_null();
         bool ok = instr->num_srcs > 1;
         for (unsigned s = 0; ok && s < instr->num_srcs; ++s) {
            pco_ref src = instr->src[s];
            if (!pco_ref_is_ssa(src) || pco_ref_has_mods_set(src) ||
                pco_ref_get_chans(src) != 1) {
               ok = false;
               break;
            }

            pco_instr *comp = writes[src.val];
            if (!comp || comp->op != PCO_OP_COMP ||
                !pco_ref_is_ssa(comp->src[0]) ||
                pco_ref_has_mods_set(comp->src[0]) ||
                pco_ref_get_imm(comp->src[1]) != s) {
               ok = false;
               break;
            }

            if (s == 0)
               base = comp->src[0];
            else if (comp->src[0].val != base.val)
               ok = false;
         }

         if (!ok || pco_ref_get_chans(base) != instr->num_srcs ||
             pco_ref_get_chans(base) != pco_ref_get_chans(instr->dest[0]) ||
             pco_ref_get_bits(base) != pco_ref_get_bits(instr->dest[0])) {
            continue;
         }

         repl[instr->dest[0].val] = base;
         has_repl[instr->dest[0].val] = true;
         any = true;
      }

      if (any) {
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               if (!has_repl[psrc->val])
                  continue;

               psrc->val = repl[psrc->val].val;
               progress = true;
            }
         }
      }

      ralloc_free(has_repl);
      ralloc_free(repl);
      ralloc_free(writes);
   }

   return progress;
}

bool pco_opt(pco_shader *shader)
{
   bool progress = false;
   struct pco_opt_ctx ctx = { .mem_ctx = ralloc_context(NULL) };

   PCO_PASS(progress, shader, pco_opt_prep_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_fold_sat);
   PCO_PASS(progress, shader, pco_opt_fold_itr_sat);
   PCO_PASS(progress, shader, pco_opt_fold_fmul_pck);
   PCO_PASS(progress, shader, pco_opt_back_prop);
   PCO_PASS(progress, shader, pco_opt_fwd_prop);
   PCO_PASS(progress, shader, jt_opt_vec_of_comps);
   /* TODO: Track whether there are any comp instructions referencing hw
    * registers resulting from the previous passes, and only run
    * pco_opt_prop_hw_comps if this is the case.
    */

   PCO_PASS(progress, shader, pco_opt_prop_hw_comps);

   PCO_PASS(progress, shader, pco_opt_lower_mods, &ctx);
   ralloc_free(ctx.mem_ctx);
   return progress;
}

static bool jt_sel_src_ok(pco_ref ref)
{
   if (ref.flr || ref.oneminus || ref.clamp || ref.elem)
      return false;

   if (pco_ref_is_ssa(ref))
      return pco_ref_get_chans(ref) == 1 && pco_ref_get_bits(ref) == 32;

   if (!pco_ref_is_hwreg(ref) || pco_ref_is_idx_reg(ref))
      return false;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_CONST:
   case PCO_REG_CLASS_SHARED:
   case PCO_REG_CLASS_COEFF:
      return true;
   default:
      return false;
   }
}

static bool jt_sel_operand(pco_instr *p, pco_ref m, pco_ref *out)
{
   if (!p || m.abs || m.flr || m.oneminus || m.clamp || m.elem)
      return false;

   if (pco_instr_get_exec_cnd(p) != PCO_EXEC_CND_E1_ZX ||
       pco_ref_has_mods_set(p->dest[0]) ||
       pco_ref_get_chans(p->dest[0]) != 1 ||
       pco_ref_get_bits(p->dest[0]) != 32 ||
       (pco_instr_has_olchk(p) && pco_instr_get_olchk(p)) ||
       (pco_instr_has_rpt(p) && pco_instr_get_rpt(p) > 1)) {
      return false;
   }

   bool mul = false;
   switch (p->op) {
   case PCO_OP_FMAD:
      if (pco_instr_get_sat(p) || pco_instr_get_lp(p))
         return false;
      out[0] = p->src[0];
      out[1] = p->src[1];
      out[2] = p->src[2];
      break;

   case PCO_OP_FMUL:
      if (pco_instr_get_sat(p))
         return false;
      out[0] = p->src[0];
      out[1] = p->src[1];
      out[2] = pco_ref_neg(pco_zero);
      mul = true;
      break;

   case PCO_OP_FADD:
      if (pco_instr_get_sat(p))
         return false;
      out[0] = p->src[0];
      out[1] = pco_fone;
      out[2] = p->src[1];
      break;

   default:
      return false;
   }

   for (unsigned i = 0; i < 3; ++i)
      if (!jt_sel_src_ok(out[i]))
         return false;

   if (m.neg) {
      out[0] = pco_ref_neg(out[0]);
      if (!mul)
         out[2] = pco_ref_neg(out[2]);
   }

   return true;
}

static bool jt_sel_place(pco_ref *s, enum pco_io base)
{
   for (unsigned t = 0; t < 2; ++t) {
      if (ref_src_map_valid(s[0], base, NULL) &&
          ref_src_map_valid(s[1], base + 1, NULL) &&
          ref_src_map_valid(s[2], base + 2, NULL)) {
         return true;
      }

      pco_ref tmp = s[0];
      s[0] = s[1];
      s[1] = tmp;
   }

   return false;
}

bool jt_opt_fuse_sel(pco_shader *shader)
{
   if (!debug_parse_bool_option(os_get_option_cached("PCO_JT_FMAD_SEL"), true))
      return false;

   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      void *mem_ctx = ralloc_context(NULL);
      pco_instr **writes =
         rzalloc_array_size(mem_ctx, sizeof(*writes), func->next_ssa);
      unsigned *num_uses =
         rzalloc_array_size(mem_ctx, sizeof(*num_uses), func->next_ssa);
      unsigned *first_use =
         rzalloc_array_size(mem_ctx, sizeof(*first_use), func->next_ssa);

      unsigned pos = 0;
      pco_foreach_instr_in_func (instr, func) {
         ++pos;
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            if (!num_uses[psrc->val]++)
               first_use[psrc->val] = pos;
         }
      }

      pos = 0;
      pco_foreach_instr_in_func_safe (instr, func) {
         ++pos;
         if (instr->op == PCO_OP_CSEL) {
            pco_ref c = instr->src[0];
            pco_ref t = instr->src[1];
            pco_ref f = instr->src[2];
            pco_instr *p = pco_ref_is_ssa(t) ? writes[t.val] : NULL;
            pco_ref o[3];
            if (!p || p->parent_block != instr->parent_block ||
                num_uses[t.val] != 1 ||
                pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
                pco_instr_get_rpt(instr) > 1 ||
                pco_ref_get_chans(instr->dest[0]) != 1 ||
                pco_ref_has_mods_set(c) || !jt_sel_src_ok(c) ||
                !ref_src_map_valid(c, PCO_IO_S4, NULL) ||
                f.flr || f.oneminus || f.clamp || f.elem ||
                !jt_sel_src_ok(pco_ref_reset_mods(f)) ||
                !ref_src_map_valid(f, PCO_IO_S3, NULL) ||
                !jt_sel_operand(p, t, o) || !jt_sel_place(o, PCO_IO_S0)) {
               continue;
            }

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_instr *fused =
               pco_fmad_csel(&b, instr->dest[0], c, o[0], o[1], o[2], f);
            xfer_set_op_mods(fused, instr);
            pco_instr_delete(p);
            pco_instr_delete(instr);
            progress = true;
            continue;
         }

         if (instr->op != PCO_OP_MAX && instr->op != PCO_OP_MIN)
            continue;

         if (pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_F32 ||
             pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
             pco_instr_get_rpt(instr) > 1 ||
             pco_ref_get_chans(instr->dest[0]) != 1 ||
             !jt_sel_src_ok(pco_ref_reset_mods(instr->src[0])) ||
             !jt_sel_src_ok(pco_ref_reset_mods(instr->src[1]))) {
            continue;
         }

         pco_ref s[6];
         pco_instr *prod[2] = { NULL, NULL };
         bool keep1 = false;

         for (unsigned i = 0; i < 2; ++i) {
            pco_ref m = instr->src[i];
            pco_instr *p = pco_ref_is_ssa(m) ? writes[m.val] : NULL;
            pco_ref *o = &s[3 * i];

            bool ok = p && p->parent_block == instr->parent_block &&
                      jt_sel_operand(p, m, o) && jt_sel_place(o, PCO_IO_S0 + 3 * i);

            if (ok && num_uses[m.val] != 1) {
               ok = i == 1 && first_use[m.val] == pos &&
                    !(pco_ref_is_ssa(instr->src[0]) &&
                      instr->src[0].val == m.val);
               keep1 = ok;
            }

            if (ok) {
               prod[i] = p;
               continue;
            }

            if (m.flr || m.oneminus || m.clamp || m.elem)
               break;

            o[0] = m;
            o[1] = pco_fone;
            o[2] = pco_ref_neg(pco_zero);
            if (!ref_src_map_valid(o[0], PCO_IO_S0 + 3 * i, NULL))
               break;
         }

         if (!prod[0] && !prod[1])
            continue;

         if (!prod[0] && pco_ref_is_null(s[0]))
            continue;

         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));
         enum pco_tst_op_main op = instr->op == PCO_OP_MAX
                                      ? PCO_TST_OP_MAIN_GREATER
                                      : PCO_TST_OP_MAIN_LESS;
         pco_instr *fused;
         if (keep1) {
            fused = pco_fmad2_selw(&b, instr->dest[0], prod[1]->dest[0],
                                   s[0], s[1], s[2], s[3], s[4], s[5]);
            writes[prod[1]->dest[0].val] = fused;
         } else {
            fused = pco_fmad2_sel(&b, instr->dest[0],
                                  s[0], s[1], s[2], s[3], s[4], s[5]);
         }

         xfer_set_op_mods(fused, instr);
         pco_instr_set_tst_op_main(fused, op);

         for (unsigned i = 0; i < 2; ++i)
            if (prod[i])
               pco_instr_delete(prod[i]);

         pco_instr_delete(instr);
         progress = true;
      }

      ralloc_free(mem_ctx);
   }

   return progress;
}


/**
 * \brief Checks whether an instruction has side-effects.
 *
 * \param[in] instr Instruction to check.
 * \return True if the instruction has side-effects.
 */
static inline bool instr_has_side_effects(pco_instr *instr)
{
   /* Atomic instructions. */
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_ATOMIC:
   case PCO_OP_FDSX:
   case PCO_OP_FDSY:

   /* TODO: we don't really want to mark this as having side-effects, but
    * idfwdf does smp without using the results.
    */
   case PCO_OP_SMP:

   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:

   case PCO_OP_OP_ATOMIC_OFFSET:

   case PCO_OP_FLUSH_DMA:

      return true;

   default:
      break;
   }

   /* TODO:
    * - gradient
    * - conditional
    * - sample writes (+ set the destination pointer to point to the write data)
    * - others
    */
   return false;
}

/**
 * \brief Performs DCE.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_dce(pco_shader *shader)
{
   bool progress = false;
   BITSET_WORD *ssa_used;
   BITSET_WORD *vreg_used;

   pco_foreach_func_in_shader (func, shader) {
      ssa_used = rzalloc_array_size(NULL,
                                    sizeof(*ssa_used),
                                    BITSET_WORDS(func->next_ssa));

      vreg_used = rzalloc_array_size(NULL,
                                     sizeof(*vreg_used),
                                     BITSET_WORDS(func->next_vreg));

      /* Collect used SSA/vreg sources. */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_vreg_ssa (psrc, instr) {
            if (pco_ref_is_ssa(*psrc))
               BITSET_SET(ssa_used, psrc->val);
            else
               BITSET_SET(vreg_used, psrc->val);
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            BITSET_SET(ssa_used, pif->cond.val);
         else
            BITSET_SET(vreg_used, pif->cond.val);
      }

      /* Remove instructions with unused SSA/vreg destinations (if they also
       * have no side-effects).
       */
      pco_foreach_instr_in_func_safe (instr, func) {
         bool has_dce_dests = false;
         bool dests_used = false;

         pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
            has_dce_dests = true;
            if (pco_ref_is_ssa(*pdest))
               dests_used |= BITSET_TEST(ssa_used, pdest->val);
            else
               dests_used |= BITSET_TEST(vreg_used, pdest->val);
         }

         if (has_dce_dests && !dests_used && !instr_has_side_effects(instr)) {
            pco_instr_delete(instr);
            progress = true;
         }
      }

      ralloc_free(vreg_used);
      ralloc_free(ssa_used);
   }

   return progress;
}

static inline bool only_uncollated_elems(pco_instr *vec)
{
   pco_foreach_instr_src (psrc, vec) {
      if (pco_ref_get_chans(*psrc) > 1)
         return false;
   }

   return true;
}

/**
 * \brief Shrinks vectors with unused components.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_shrink_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         /* Can't shrink if has collated elems. */
         if (!only_uncollated_elems(vec))
            continue;

         pco_ref *pdest = &vec->dest[0];
         unsigned chans_used = 0;
         unsigned chans = pco_ref_get_chans(*pdest);
         pco_foreach_instr_in_func_from (instr, vec) {
            if (instr->op == PCO_OP_COMP) {
               pco_ref src = instr->src[0];
               if (!pco_ref_is_ssa(src))
                  continue;

               if (src.val != pdest->val)
                  continue;

               unsigned offset = pco_ref_get_imm(instr->src[1]);
               chans_used = MAX2(chans_used, offset);

               continue;
            }

            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val == pdest->val) {
                  chans_used = MAX2(chans_used, pco_ref_get_chans(*psrc) - 1);
               }
            }
         }

         ++chans_used;
         assert(chans_used <= chans);

         /* Whole vec used, skip. */
         if (chans_used == chans)
            continue;

         /* Update the vec. */
         vec->num_srcs = chans_used;
         *pdest = pco_ref_chans(*pdest, chans_used);

         progress = true;
      }
   }

   return progress;
}

bool pco_opt_comp_only_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         bool used_by_noncomps = false;
         pco_ref dest = vec->dest[0];

         struct util_dynarray comps = UTIL_DYNARRAY_INIT;

         pco_foreach_instr_in_func_from (instr, vec) {
            if (instr->op == PCO_OP_COMP) {
               if (instr->src[0].val == dest.val) {
                  util_dynarray_append(&comps, instr);
               }

               continue;
            }

            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val == dest.val) {
                  used_by_noncomps = true;
                  break;
               }
            }

            if (used_by_noncomps)
               break;
         }

         if (used_by_noncomps) {
            util_dynarray_fini(&comps);
            continue;
         }

         /* Has collated vec, skip. */
         /* TODO: support this. */
         if (vec->num_srcs != util_dynarray_num_elements(&comps, pco_instr *)) {
            util_dynarray_fini(&comps);
            continue;
         }

         util_dynarray_foreach (&comps, pco_instr *, _comp) {
            pco_instr *comp = *_comp;
            pco_ref dest = comp->dest[0];
            assert(pco_ref_is_ssa(dest));

            unsigned offset = pco_ref_get_imm(comp->src[1]);
            assert(offset < vec->num_srcs);

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(comp));
            pco_mov(&b, comp->dest[0], vec->src[offset]);

            pco_instr_delete(comp);
         }

         util_dynarray_fini(&comps);
         progress = true;
      }
   }

   return progress;
}
