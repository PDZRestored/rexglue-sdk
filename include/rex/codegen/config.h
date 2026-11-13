/**
 * @file        rexcodegen/internal/config.h
 * @brief       Recompiler configuration types
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <toml++/toml.hpp>

#include <rex/codegen/function_graph.h>  // For JumpTable

namespace rex::codegen {

struct MidAsmHook {
  std::string name;
  std::vector<std::string> registers;

  bool ret = false;
  bool returnOnTrue = false;
  bool returnOnFalse = false;

  uint32_t jumpAddress = 0;
  uint32_t jumpAddressOnTrue = 0;
  uint32_t jumpAddressOnFalse = 0;

  bool afterInstruction = false;
};

// Unified function/chunk configuration
// A "chunk" is simply a function entry with a non-zero parent field
struct FunctionConfig {
  uint32_t size = 0;    // Explicit size in bytes (mutually exclusive with end)
  uint32_t end = 0;     // End address, exclusive (mutually exclusive with size)
  std::string name;     // Custom symbol name (empty = auto-generate sub_XXXXXXXX)
  uint32_t parent = 0;  // Parent function address (0 = standalone, non-zero = chunk)

  // Keep non-volatiles in ctx instead of localizing them. Marks an MSVC SEH
  // funclet, which reads the registers its owner left live and would see a zero
  // from a local. Callers sync their localized copies across the call site.
  bool shareRegisters = false;

  // Get effective size (prefers size over end)
  uint32_t getSize(uint32_t address) const {
    return size ? size : (end > address ? end - address : 0);
  }
  // Returns true if this is a discontinuous chunk belonging to a parent function
  bool isChunk() const { return parent != 0; }
};

// Section info for analysis output
struct SectionInfo {
  std::string name;
  uint64_t address = 0;
  uint64_t size = 0;
  std::string flags;  // "rx", "rw", "r" etc.
};

// Function entry for analysis output
struct FunctionEntry {
  uint64_t address = 0;
  uint64_t size = 0;
  std::string name;  // optional, defaults to "sub_XXXXXXXX"
};

struct RecompilerConfig {
  // === Required user-provided fields ===
  std::string projectName = "rex";  ///< Project name for output files
  std::string filePath;             ///< Path to XEX/ELF file
  std::string outDirectoryPath;     ///< Output directory for generated code
  std::string templateDir;          ///< Optional custom template directory for overrides

  /// Every TOML that fed this config, in load order. LoadFromTable() gets a
  /// parsed table, so a manifest-embedded entry omits the manifest itself.
  std::vector<std::string> loadedFiles;

  // === Code generation options (optional) ===
  bool skipLr = false;
  bool ctrAsLocalVariable = false;
  bool xerAsLocalVariable = false;
  bool reservedRegisterAsLocalVariable = false;
  bool skipMsr = false;
  bool crRegistersAsLocalVariables = false;
  bool nonArgumentRegistersAsLocalVariables = false;
  bool nonVolatileRegistersAsLocalVariables = false;
  bool generateExceptionHandlers = false;  ///< Generate SEH exception handler wrappers

  // === Code generation speed-ups (all off by default: off reproduces the output byte for byte) ===
  /// inline_save_restore: a bl / b to a register save / restore helper (__savegprlr_N,
  /// __restgprlr_N, __savefpr_N, __restfpr_N, __savevmx_N, __restvmx_N) emits that helper's own
  /// generated statements in place of the call. Same stores / loads in the same order.
  bool inlineSaveRestore = false;
  /// stack_direct_access: D-form loads / stores whose base register is r1 (the stack pointer) use
  /// REX_SLOAD_* / REX_SSTORE_*, which skip REX_PHYS_HOST_OFFSET: guest stacks live in
  /// 0x70000000-0x7F000000, so r1 + a 16-bit displacement is never in the 0xE0000000 view.
  bool stackDirectAccess = false;
  /// stack_direct_access_verify: the REX_S* macros keep the offset and report any address at or
  /// above 0xE0000000 (rex_codegen_stack_fault); proof runs only.
  bool stackDirectAccessVerify = false;
  /// local_registers: a function's guest registers (rN, fN, vN, crN, ctr, xer, reserved) as C++
  /// locals, written back to ctx before every call / trap / MMIO access / return and reloaded
  /// after every call, so the context is exactly as without the option wherever anything outside
  /// the function can see it. Functions with setjmp / longjmp, SEH, mid-asm hooks, shared
  /// registers, atomics, the global lock or MMIO stay as generated.
  bool localRegisters = false;
  /// local_registers_functions: when non-empty, only these function addresses are localized.
  std::unordered_set<uint32_t> localRegistersFunctions;
  /// local_registers_exclude: never localized.
  std::unordered_set<uint32_t> localRegistersExclude;
  /// local_registers_max_work: skip a function whose registers x sync points exceeds this (compile
  /// time); 0 = no limit.
  uint32_t localRegistersMaxWork = 0;
  /// local_registers_verify: proof builds. Each localized function's __imp__ is its ctx-only body,
  /// instrumented, with the localized body beside it as a lockstep shadow (rex/ppc/lockstep.h).
  bool localRegistersVerify = false;
  /// iso_volatile: the generated code is built with standard (ISO) volatile semantics
  /// (-fno-ms-volatile; the project's CMake adds the flag when this is on) instead of clang's
  /// Windows default, where every volatile load / store is an atomic acquire / release access that
  /// the optimiser treats as touching all memory (so the guest registers in ctx are written back
  /// and re-read around every guest memory access). The guest accesses the builders emit without
  /// volatile (vector loads / stores, dcbz, the lwarx read) become volatile too, so each function
  /// still makes exactly the same guest memory accesses in the same order.
  bool isoVolatile = false;
  /// phys_offset_branch: the +0x1000 host offset of the 0xE0000000 view (REX_PHYS_HOST_OFFSET) is
  /// applied on a separate, unlikely path (compare + branch) instead of being computed for every
  /// access (compare, set, shift, add). Same host address for every guest address.
  bool physOffsetBranch = false;
  /// direct_calls: a generated function that nothing replaces (no hook, no SDK implementation: its
  /// name is not in replaced_functions) is defined with a strong alias (DEFINE_REX_FUNC_FINAL)
  /// instead of the weak, replaceable one, and calls to it go straight to its body
  /// (__imp__name), so the optimiser may inline them. A hook written later for such a function
  /// is a duplicate symbol at link time, never a silently skipped hook.
  bool directCalls = false;
  /// prefetch_hints: dcbt / dcbtst (the guest's cache prefetch hints, dropped otherwise) become host
  /// prefetches of the same 128-byte guest line. A prefetch changes no register and no memory and
  /// never faults.
  bool prefetchHints = false;
  /// replaced_functions: names (sub_XXXXXXXX, __savegprlr_N ...) that a hook or the SDK defines.
  std::unordered_set<std::string> replacedFunctions;

  // === Analysis tuning (optional) ===
  uint32_t maxJumpExtension = 65536;  ///< Max bytes to extend function for jump table targets
  uint32_t dataRegionThreshold = 16;  ///< Consecutive invalid instructions to mark as data region
  uint32_t largeFunctionThreshold = 1048576;  ///< 1MB - warn if function exceeds this size

  // Optional override for DLL module flag. If unset, the orchestrator infers
  // from the module's position in the manifest (entrypoint = false, modules = true).
  std::optional<bool> isDll;

  // === Manual overrides ===
  std::unordered_map<uint32_t, FunctionConfig> functions;  ///< Function/chunk configuration
  std::unordered_map<uint32_t, JumpTable> switchTables;
  std::unordered_map<uint32_t, MidAsmHook> midAsmHooks;
  uint32_t longJmpAddress = 0;
  uint32_t setJmpAddress = 0;

  // === rexcrt: CRT function address overrides ===
  // Maps function name -> guest address (e.g. "CreateFileA" -> 0x8248B780)
  // Parsed from [rexcrt] TOML table. Codegen generates rexcrt_<Name> entries.
  std::unordered_map<std::string, uint32_t> rexcrtFunctions;

  // === User hints (merged with analysis results in AnalysisState) ===
  std::unordered_map<uint32_t, uint32_t> invalidInstructionHints;  ///< addr -> size
  std::unordered_set<uint32_t>
      knownIndirectCallHints;  ///< bctr addresses that are vtable/computed calls
  std::vector<uint32_t> exceptionHandlerFuncHints;  ///< Additional exception handler addresses

  /**
   * Load configuration from a TOML file.
   *
   * Supports an optional `includes` array for layered config. Paths in
   * `includes` resolve relative to the including file's directory.  Merge
   * semantics: scalars last-wins, keyed tables additive (same key = last
   * wins), arrays-of-tables deduplicated by primary key, sets additive.
   *
   * @param configFilePath Path to the TOML config file
   * @return true on success, false on error (parse failure, circular
   *         include, depth exceeded)
   */
  bool Load(const std::string_view& configFilePath);

  /**
   * Load configuration from an in-memory TOML table (e.g. an inline binary
   * entry inside a manifest). Includes referenced from the table resolve
   * relative to `base_dir`. Same merge semantics as Load().
   */
  bool LoadFromTable(const toml::table& tbl, const std::filesystem::path& base_dir);

  /// Validation result containing warnings and errors.
  struct ValidationResult {
    bool valid = true;                  ///< true if no errors (warnings OK)
    std::vector<std::string> warnings;  ///< Non-fatal issues
    std::vector<std::string> errors;    ///< Fatal issues that block codegen

    explicit operator bool() const { return valid; }
  };

  /**
   * Validate the loaded configuration.
   * Checks address alignment, required fields, and sanity constraints.
   * @return ValidationResult with warnings and errors
   */
  ValidationResult Validate() const;
};

}  // namespace rex::codegen
