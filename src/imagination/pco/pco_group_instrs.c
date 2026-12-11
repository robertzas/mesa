/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_group_instrs.c
 *
 * \brief PCO instruction grouping pass.
 */

#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_map.h"
#include "util/macros.h"
#include "util/u_debug.h"

#include <stdbool.h>

DEBUG_GET_ONCE_BOOL_OPTION(jt_pack_p1, "PCO_JT_PACK_P1", true)
DEBUG_GET_ONCE_BOOL_OPTION(jt_groups, "PCO_JT_GROUPS", false)
DEBUG_GET_ONCE_BOOL_OPTION(jt_pack_slide, "PCO_JT_PACK_SLIDE", true)

DEBUG_GET_ONCE_BOOL_OPTION(jt_pair_hoist, "PCO_JT_PAIR_HOIST", true)

static bool jt_refs_overlap(pco_ref a, pco_ref b)
{
    if (pco_ref_is_idx_reg(a) || pco_ref_is_idx_reg(b))
       return true;

    if (!pco_ref_is_reg(a) || !pco_ref_is_reg(b))
       return false;

    if (pco_ref_get_reg_class(a) != pco_ref_get_reg_class(b))
       return false;

    unsigned ai = pco_ref_get_reg_index(a);
    unsigned bi = pco_ref_get_reg_index(b);
    return ai < bi + pco_ref_get_chans(b) && bi < ai + pco_ref_get_chans(a);
}

static bool jt_p1_op(const pco_instr *instr)
{
    switch (instr->op) {
    case PCO_OP_FADD:
    case PCO_OP_FMUL:
    case PCO_OP_FMAD:
    case PCO_OP_MBYP:
    case PCO_OP_FDSX:
    case PCO_OP_FDSY:
       return true;
    default:
       return false;
    }
}

static bool jt_mid_op(const pco_instr *instr)
{
    switch (instr->op) {
    case PCO_OP_FADD:
    case PCO_OP_FMUL:
    case PCO_OP_FMAD:
    case PCO_OP_MBYP:
    case PCO_OP_FDSX:
    case PCO_OP_FDSY:
    case PCO_OP_FRCP:
    case PCO_OP_FRSQ:
    case PCO_OP_MAX:
    case PCO_OP_MIN:
    case PCO_OP_CSEL:
    case PCO_OP_FMAD2_SEL:
    case PCO_OP_FMAD2_SELW:
    case PCO_OP_FMAD_CSEL:
       return true;
    default:
       return false;
    }
}

static bool jt_plain(pco_instr *instr)
{
    if ((pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
        (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
        (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
        (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1)) {
       return false;
    }

    pco_foreach_instr_src (psrc, instr)
       if (pco_ref_is_drc(*psrc))
          return false;

    pco_foreach_instr_dest (pdest, instr)
       if (pco_ref_is_drc(*pdest))
          return false;

    return true;
}

static bool jt_can_pair(pco_instr *a, pco_instr *c)
{
    if (!jt_p1_op(a) || !jt_p1_op(c) || !jt_plain(a) || !jt_plain(c))
       return false;

    if (a->num_dests != 1 || c->num_dests != 1 ||
        a->num_srcs > ROGUE_ALU_INPUT_GROUP_SIZE ||
        c->num_srcs > ROGUE_ALU_INPUT_GROUP_SIZE ||
        !pco_ref_is_temp(a->dest[0]) || !pco_ref_is_temp(c->dest[0]) ||
        pco_instr_get_exec_cnd(a) != pco_instr_get_exec_cnd(c) ||
        jt_refs_overlap(a->dest[0], c->dest[0])) {
       return false;
    }

    for (unsigned s = 0; s < c->num_srcs; ++s) {
       if (jt_refs_overlap(c->src[s], a->dest[0]) ||
           !ref_src_map_valid(c->src[s], PCO_IO_S3 + s, NULL)) {
          return false;
       }
    }

    return true;
}

static bool jt_can_hoist_over(pco_instr *x, pco_instr *c)
{
    if (!jt_mid_op(x) || !jt_plain(x))
       return false;

    pco_foreach_instr_dest (pdest, x) {
       if (jt_refs_overlap(*pdest, c->dest[0]))
          return false;

       for (unsigned s = 0; s < c->num_srcs; ++s)
          if (jt_refs_overlap(*pdest, c->src[s]))
             return false;
    }

    pco_foreach_instr_src (psrc, x)
       if (jt_refs_overlap(*psrc, c->dest[0]))
          return false;

    return true;
}

static inline pco_instr *jt_next(pco_instr *instr)
{
    return pco_is_last_instr(instr) ? NULL
                                    : list_entry(instr->link.next, pco_instr, link);
}

static void jt_hoist_pairs(pco_block *block)
{
    pco_instr *a = pco_first_instr(block);

    while (a) {
       pco_instr *next = jt_next(a);
       if (!next)
          break;

       if (jt_can_pair(a, next)) {
          a = jt_next(next);
          continue;
       }

       pco_instr *found = NULL;
       if (jt_p1_op(a) && jt_plain(a)) {
          pco_instr *c = next;
          for (unsigned n = 0; n < 8 && c; ++n) {
             pco_instr *cn = jt_next(c);
             if (!cn)
                break;

             if (!jt_can_hoist_over(c, cn) && jt_can_pair(a, cn))
                break;

             if (jt_can_pair(a, cn)) {
                bool ok = true;
                for (pco_instr *x = next; ok && x != cn; x = jt_next(x))
                   ok = jt_can_hoist_over(x, cn);

                if (ok) {
                   found = cn;
                   break;
                }
             }

             if (!jt_mid_op(c) || !jt_plain(c))
                break;

             c = cn;
          }
       }

       if (found) {
          list_del(&found->link);
          list_add(&found->link, &a->link);
          a = jt_next(found);
          continue;
       }

       a = next;
    }
}


/**
 * \brief Calculates the decode-assist value for an instruction group.
 *
 * \param[in] igrp PCO instruction group.
 * \return The decode-assist value.
 */
static inline unsigned calc_da(pco_igrp *igrp)
{
   unsigned da = igrp->enc.len.hdr;
   bool no_srcs_dests = !igrp->enc.len.lower_srcs &&
                        !igrp->enc.len.upper_srcs && !igrp->enc.len.dests;

   switch (igrp->hdr.alutype) {
   case PCO_ALUTYPE_MAIN:
   case PCO_ALUTYPE_BITWISE: {
      pco_foreach_phase_rev (p) {
         if (igrp->hdr.alutype == PCO_ALUTYPE_BITWISE || p > PCO_OP_PHASE_1)
            da += igrp->enc.len.instrs[p];
      }
      break;
   }

   case PCO_ALUTYPE_CONTROL:
      if (no_srcs_dests)
         return 0;

      da += igrp->enc.len.instrs[PCO_OP_PHASE_CTRL];
      break;

   default:
      UNREACHABLE("");
   }

   return da;
}

/**
 * \brief Calculates the lengths for an instruction group.
 *
 * \param[in,out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_lengths(pco_igrp *igrp, unsigned *offset_bytes)
{
   unsigned total_length = 0;

   igrp->enc.len.hdr = pco_igrp_hdr_bytes(igrp->variant.hdr);
   total_length += igrp->enc.len.hdr;

   igrp->enc.len.lower_srcs = pco_src_bytes(igrp->variant.lower_src);
   total_length += igrp->enc.len.lower_srcs;

   igrp->enc.len.upper_srcs = pco_src_bytes(igrp->variant.upper_src);
   total_length += igrp->enc.len.upper_srcs;

   igrp->enc.len.iss = pco_iss_bytes(igrp->variant.iss);
   total_length += igrp->enc.len.iss;

   igrp->enc.len.dests = pco_dst_bytes(igrp->variant.dest);
   total_length += igrp->enc.len.dests;

   pco_foreach_phase_in_igrp (igrp, phase) {
      switch (igrp->hdr.alutype) {
      case PCO_ALUTYPE_MAIN:
         if (phase == PCO_OP_PHASE_BACKEND) {
            igrp->enc.len.instrs[phase] =
               pco_backend_bytes(igrp->variant.instr[phase].backend);
         } else {
            igrp->enc.len.instrs[phase] =
               pco_main_bytes(igrp->variant.instr[phase].main);
         }
         break;

      case PCO_ALUTYPE_BITWISE:
         igrp->enc.len.instrs[phase] =
            pco_bitwise_bytes(igrp->variant.instr[phase].bitwise);
         break;

      case PCO_ALUTYPE_CONTROL:
         igrp->enc.len.instrs[phase] =
            pco_ctrl_bytes(igrp->variant.instr[phase].control);
         break;

      default:
         UNREACHABLE("");
      }

      total_length += igrp->enc.len.instrs[phase];
   }

   igrp->enc.len.word_padding = total_length % 2;
   total_length += igrp->enc.len.word_padding;

   igrp->enc.len.total = total_length;

   /* Set igrp header length and decode-assist. */
   igrp->hdr.length = igrp->enc.len.total / 2;
   igrp->hdr.da = calc_da(igrp);

   /* Set offset and update running offset byte count. */
   igrp->enc.offset = *offset_bytes;
   *offset_bytes += igrp->enc.len.total;
}

/**
 * \brief Calculates the alignment padding to be applied to
 *        the last instruction group in the shader.
 *
 * \param[in,out] last_igrp The last instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_align_padding(pco_igrp *last_igrp,
                                      unsigned *offset_bytes)
{
   /* We should never end up with a completely empty shader. */
   assert(last_igrp);

   unsigned total_align = last_igrp->enc.len.total % ROGUE_ICACHE_ALIGN;
   unsigned offset_align = last_igrp->enc.offset % ROGUE_ICACHE_ALIGN;

   if (total_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - total_align;
      *offset_bytes += padding;

      /* Pad the size of the last igrp. */
      last_igrp->enc.len.align_padding += padding;
      last_igrp->enc.len.total += padding;

      /* Update the last igrp header length. */
      last_igrp->hdr.length = last_igrp->enc.len.total / 2;
   }

   if (offset_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - offset_align;
      *offset_bytes += padding;

      /* Pad the size of the penultimate igrp. */
      pco_igrp *penultimate_igrp = pco_prev_igrp(last_igrp);

      /* If we only have one igrp then its offset will be zero. */
      assert(penultimate_igrp);

      penultimate_igrp->enc.len.align_padding += padding;
      penultimate_igrp->enc.len.total += padding;

      /* Update the penultimate igrp header length. */
      penultimate_igrp->hdr.length = penultimate_igrp->enc.len.total / 2;

      /* Update the offset of the last igrp. */
      last_igrp->enc.offset += padding;
   }
}

static bool pco_op_packable_in_phase1(enum pco_op op)
{
    switch (op) {
    case PCO_OP_FADD:
    case PCO_OP_FMUL:
    case PCO_OP_FMAD:
    case PCO_OP_FADD_LP:
    case PCO_OP_FMUL_LP:
    case PCO_OP_MBYP:
    case PCO_OP_FDSX:
    case PCO_OP_FDSY:
       return true;

    default:
       return false;
    }
}

static bool pco_igrps_packable(pco_igrp *a, pco_igrp *b)
{
    pco_instr *ia = a->instrs[PCO_OP_PHASE_0];
    pco_instr *ib = b->instrs[PCO_OP_PHASE_0];

    if (!ia || !ib)
       return false;

    pco_foreach_phase_in_igrp (a, p)
       if (p != PCO_OP_PHASE_0)
          return false;

    pco_foreach_phase_in_igrp (b, p)
       if (p != PCO_OP_PHASE_0)
          return false;

    if (a->hdr.alutype != PCO_ALUTYPE_MAIN || b->hdr.alutype != PCO_ALUTYPE_MAIN)
       return false;

    if (a->hdr.oporg != PCO_OPORG_P0 || b->hdr.oporg != PCO_OPORG_P0)
       return false;

    if (!pco_op_packable_in_phase1(ia->op) || !pco_op_packable_in_phase1(ib->op))
       return false;

    if (ia->num_dests != 1 || ib->num_dests != 1)
       return false;

    if (ia->num_srcs > ROGUE_ALU_INPUT_GROUP_SIZE ||
        ib->num_srcs > ROGUE_ALU_INPUT_GROUP_SIZE)
       return false;

    if (a->hdr.end || b->hdr.end || a->hdr.atom || b->hdr.atom)
       return false;

    if (a->hdr.rpt != 1 || b->hdr.rpt != 1)
       return false;

    if (a->hdr.cc != b->hdr.cc || a->hdr.olchk != b->hdr.olchk)
       return false;

    for (unsigned i = 0; i < ROGUE_MAX_ALU_INTERNAL_SOURCES; ++i) {
       if (i == 4) {
          if (pco_ref_is_null(a->iss.is[i]) || pco_ref_is_null(b->iss.is[i]))
             return false;
       } else if (!pco_ref_is_null(a->iss.is[i]) ||
                  !pco_ref_is_null(b->iss.is[i])) {
          return false;
       }
    }

    if (pco_ref_is_null(a->dests.w[0]) || !pco_ref_is_null(a->dests.w[1]))
       return false;

    if (pco_ref_is_null(b->dests.w[0]) || !pco_ref_is_null(b->dests.w[1]))
       return false;

    for (unsigned s = 0; s < ROGUE_ALU_INPUT_GROUP_SIZE; ++s) {
       if (!pco_ref_is_null(a->srcs.s[s]) && pco_ref_is_drc(a->srcs.s[s]))
          return false;

       if (!pco_ref_is_null(b->srcs.s[s]))
          if (pco_ref_is_drc(b->srcs.s[s]) ||
              !ref_src_map_valid(b->srcs.s[s], PCO_IO_S3 + s, NULL))
             return false;
    }

    if (!pco_ref_is_temp(a->dests.w[0]) || !pco_ref_is_temp(b->dests.w[0]))
       return false;

    if (pco_refs_are_equal(a->dests.w[0], b->dests.w[0], false))
       return false;

    for (unsigned s = 0; s < ROGUE_ALU_INPUT_GROUP_SIZE; ++s)
       if (!pco_ref_is_null(b->srcs.s[s]) &&
           pco_refs_are_equal(b->srcs.s[s], a->dests.w[0], false))
          return false;

    return true;
}

static void pco_igrp_pack_phase1(pco_igrp *a, pco_igrp *b)
{
    pco_instr *ib = b->instrs[PCO_OP_PHASE_0];

    a->instrs[PCO_OP_PHASE_1] = ib;
    ib->phase = PCO_OP_PHASE_1;
    ib->parent_igrp = a;
    ralloc_steal(a, ib);

    for (unsigned s = 0; s < ib->num_srcs; ++s) {
       a->srcs.s[ROGUE_ALU_INPUT_GROUP_SIZE + s] = b->srcs.s[s];
       ib->src[s].val = PCO_IO_S3 + s;
    }

    a->iss.is[5] = pco_ref_io(PCO_IO_FT1);

    a->dests.w[1] = b->dests.w[0];
    ib->dest[0].val = PCO_IO_FT1;

    a->variant.instr[PCO_OP_PHASE_1].main =
       b->variant.instr[PCO_OP_PHASE_0].main;

    a->hdr.oporg = PCO_OPORG_P0_P1;
    a->hdr.w0p = true;
    a->hdr.w1p = true;

    a->variant.hdr = pco_igrp_hdr_variant(a);
    a->variant.lower_src = pco_igrp_src_variant(a, false);
    a->variant.upper_src = pco_igrp_src_variant(a, true);
    a->variant.iss = pco_igrp_iss_variant(a);
    a->variant.dest = pco_igrp_dest_variant(a);
}

/**
 * \brief Groups PCO instructions into instruction groups.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_group_instrs(pco_shader *shader)
{
    pco_builder b;
    pco_igrp *igrp = NULL;
    unsigned offset_bytes = 0;

    assert(!shader->is_grouped);

    pco_foreach_func_in_shader (func, shader) {
       /* TODO: double check that *start* alignment is satisfied by
        * calc_align_padding when having multiple functions?
        */
       pco_foreach_block_in_func (block, func) {
          if (debug_get_option_jt_pair_hoist() && debug_get_option_jt_pack_p1())
             jt_hoist_pairs(block);

          b = pco_builder_create(func, pco_cursor_before_block(block));

          pco_igrp *pending = NULL;
          pco_instr *instr = pco_first_instr(block);

          while (pending || instr) {
             if (!pending) {
                pco_instr *next =
                   pco_is_last_instr(instr) ? NULL : list_entry(instr->link.next, pco_instr, link);
                pending = pco_igrp_create(func);
                pco_map_igrp(pending, instr);
                instr = next;
             }

             igrp = pending;
             pending = NULL;

             if (instr) {
                pco_instr *next =
                   pco_is_last_instr(instr) ? NULL : list_entry(instr->link.next, pco_instr, link);
                pco_igrp *igrp2 = pco_igrp_create(func);
                pco_map_igrp(igrp2, instr);
                instr = next;

                if (debug_get_option_jt_pack_p1() && pco_igrps_packable(igrp, igrp2)) {
                   pco_igrp_pack_phase1(igrp, igrp2);
                   ralloc_free(igrp2);
                } else if (debug_get_option_jt_pack_slide()) {
                   pending = igrp2;
                } else {
                   calc_lengths(igrp, &offset_bytes);
                   pco_builder_insert_igrp(&b, igrp);
                   igrp = igrp2;
                }
             }

             calc_lengths(igrp, &offset_bytes);
             pco_builder_insert_igrp(&b, igrp);
          }
       }

      /* Ensure the final instruction group has a total size and offset
       * that are a multiple of the icache alignment.
       */
      calc_align_padding(igrp, &offset_bytes);

      if (debug_get_option_jt_groups()) {
         unsigned n_igrps = 0, n_instrs = 0;

         pco_foreach_igrp_in_func (igrp, func) {
            ++n_igrps;

            pco_foreach_phase_in_igrp (igrp, p)
               if (igrp->instrs[p])
                  ++n_instrs;
         }

         fprintf(stderr, "pco: %u groups, %u instrs\n", n_igrps, n_instrs);
      }
   }

   shader->is_grouped = true;
   return true;
}
