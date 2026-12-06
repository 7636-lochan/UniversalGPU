#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Tooling/CommonOptionsParser.h"
#include "clang/Tooling/Tooling.h"
#include "clang/Tooling/ArgumentsAdjusters.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace clang;
using namespace clang::tooling;

static llvm::cl::OptionCategory MyToolCategory("cuda-launch-parser");
static int TempVarCounter = 0;
static int LoopCounter = 0;
static int WarpSize = 32;

static std::set<std::string> EmittedFunctions;
static std::vector<std::string> FunctionBodies;

static llvm::cl::opt<int> WarpSizeOpt(
    "warp-size",
    llvm::cl::desc("Target warp/wavefront size: 32 for NVIDIA/AMD RDNA/Intel, 64 for AMD CDNA"),
    llvm::cl::init(32),
    llvm::cl::cat(MyToolCategory));

std::string mlirType(QualType T) {
    if (T->isFloatingType()) {
        if (T->isSpecificBuiltinType(BuiltinType::Half)) return "f16";
        if (T->isSpecificBuiltinType(BuiltinType::Double)) return "f64";
        return "f32";
    }
    if (T->isBooleanType()) return "i1";
    return "index";
}

bool isFloatLike(QualType T) { return T->isFloatingType(); }
std::string exprType(const Expr *E) { return mlirType(E->getType()); }

int pointerDepth(QualType T) {
    int depth = 0;
    while (T->isPointerType()) {
        depth++;
        T = T->getPointeeType();
    }
    return depth;
}

std::string memrefType(int dims, const std::string &elem) {
    std::string s = "memref<";
    for (int i = 0; i < dims; i++) s += "?x";
    s += elem + ">";
    return s;
}

struct Symbol {
    std::string mlirName;
    std::string type;
    bool isMemref;
    int dims;
};

class CudaLauncher {
public:
    std::map<std::string, Symbol> symbols;
    raw_ostream &OS;
    bool isKernel;

    CudaLauncher(raw_ostream &OS, bool isKernel = false) : OS(OS), isKernel(isKernel) {}

    void declare(const std::string &name, const std::string &mlirName,
                 const std::string &type, bool isMemref, int dims = 1) {
        symbols[name] = {mlirName, type, isMemref, dims};
    }

    std::string lookup(const std::string &name) {
        if (symbols.count(name)) return symbols[name].mlirName;
        return "%" + name;
    }

    // Preserves exact memref type (including #gpu.address_space<workgroup> for __shared__)
    std::string lookupMemrefType(const Expr *baseExpr, int fallbackDims, const std::string &fallbackElem) {
        if (const auto *DRE = dyn_cast<DeclRefExpr>(baseExpr->IgnoreParenImpCasts())) {
            std::string name = DRE->getDecl()->getNameAsString();
            if (symbols.count(name) && symbols[name].isMemref) {
                return symbols[name].type;
            }
        }
        return memrefType(fallbackDims, fallbackElem);
    }
};

bool isBooleanExpr(const Expr *E) {
    if (!E) return false;
    if (E->getType()->isBooleanType()) return true;
    const Expr *inner = E->IgnoreParenImpCasts();
    if (const auto *BO = dyn_cast<BinaryOperator>(inner)) {
        int op = BO->getOpcode();
        if (op == BO_LT || op == BO_GT || op == BO_LE || op == BO_GE || op == BO_EQ || op == BO_NE)
            return true;
        if (op == BO_LAnd || op == BO_LOr) return true;
    }
    return false;
}

CompoundAssignOperator *findAccumulation(Stmt *S) {
    if (!S) return nullptr;
    if (auto *CAO = dyn_cast<CompoundAssignOperator>(S))
        if (CAO->getOpcode() == BO_AddAssign) return CAO;
    for (Stmt *C : S->children())
        if (auto *F = findAccumulation(C)) return F;
    return nullptr;
}

std::string translateExpr(const Expr *E, CudaLauncher &L);

std::string translateExpr(const Expr *E, CudaLauncher &L) {
    if (!E) return "";
    E = E->IgnoreParenImpCasts();

    if (const auto *CE = dyn_cast<CallExpr>(E)) {
        if (const auto *FD = CE->getDirectCallee()) {
            std::string name = FD->getNameAsString();

            if ((name == "__shfl_sync" || name == "__shfl_down_sync" ||
                 name == "__shfl_up_sync" || name == "__shfl_xor_sync") && CE->getNumArgs() >= 3) {
                std::string val = translateExpr(CE->getArg(1), L);
                std::string delta = translateExpr(CE->getArg(2), L);
                std::string valTy = exprType(CE->getArg(1));

                std::string mode = "idx";
                if (name == "__shfl_down_sync") mode = "down";
                else if (name == "__shfl_up_sync") mode = "up";
                else if (name == "__shfl_xor_sync") mode = "xor";

                std::string deltaI32 = "%shfl_off_" + std::to_string(TempVarCounter++);
                std::string widthI32 = "%shfl_w_" + std::to_string(TempVarCounter++);
                std::string res = "%" + std::to_string(TempVarCounter++);
                std::string valid = "%shfl_ok_" + std::to_string(TempVarCounter++);

                L.OS << "      " << deltaI32 << " = arith.index_cast " << delta << " : index to i32\n";
                L.OS << "      " << widthI32 << " = arith.constant " << WarpSize << " : i32\n";
                L.OS << "      " << res << ", " << valid << " = gpu.shuffle " << mode << " "
                     << val << ", " << deltaI32 << ", " << widthI32 << " : " << valTy << "\n";
                return res;
            }

            if (name == "atomicAdd" && CE->getNumArgs() >= 2) {
                std::string val = translateExpr(CE->getArg(1), L);
                std::string ty = exprType(CE->getArg(1));
                const Expr *ptrE = CE->getArg(0)->IgnoreParenImpCasts();
                if (const auto *UO = dyn_cast<UnaryOperator>(ptrE)) {
                    if (UO->getOpcode() == UO_AddrOf) ptrE = UO->getSubExpr()->IgnoreParenImpCasts();
                }
                if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(ptrE)) {
                    std::string arr = translateExpr(ASE->getBase(), L);
                    std::string idx = translateExpr(ASE->getIdx(), L);
                    std::string mty = L.lookupMemrefType(ASE->getBase(), 1, ty);
                    std::string rmwOp = isFloatLike(CE->getArg(1)->getType()) ? "addf" : "addi";
                    std::string v = "%" + std::to_string(TempVarCounter++);
                    L.OS << "      " << v << " = memref.atomic_rmw " << rmwOp << " " << val << ", "
                         << arr << "[" << idx << "] : (" << ty << ", " << mty << ") -> " << ty << "\n";
                    return v;
                }
                return val;
            }


            if (name == "__syncthreads" || name == "__syncwarp") {
                L.OS << "      gpu.barrier\n";
                return "";
            }

            if (FD->hasAttr<CUDADeviceAttr>() && !FD->hasAttr<CUDAGlobalAttr>()) {
                std::string args;
                for (unsigned i = 0; i < CE->getNumArgs(); i++) {
                    if (i > 0) args += ", ";
                    args += translateExpr(CE->getArg(i), L);
                }
                std::string retType = mlirType(FD->getReturnType());
                std::string v = "%" + std::to_string(TempVarCounter++);
                L.OS << "      " << v << " = func.call @" << name << "(" << args << ") : (";
                for (unsigned i = 0; i < CE->getNumArgs(); i++) {
                    if (i > 0) L.OS << ", ";
                    L.OS << mlirType(CE->getArg(i)->getType());
                }
                L.OS << ") -> " << retType << "\n";
                return v;
            }


        }
    }

    if (const auto *Cast = dyn_cast<CXXStaticCastExpr>(E)) {
        std::string src = translateExpr(Cast->getSubExpr(), L);
        std::string dstType = mlirType(Cast->getType());
        std::string srcType = mlirType(Cast->getSubExpr()->getType());
        if (dstType != srcType) {
            std::string v = "%" + std::to_string(TempVarCounter++);
            L.OS << "      " << v << " = arith.extf " << src << " : " << srcType << " to " << dstType << "\n";
            return v;
        }
        return src;
    }

    if (const auto *IL = dyn_cast<IntegerLiteral>(E)) {
        uint64_t val = IL->getValue().getZExtValue();
        std::string name = "%c" + std::to_string(val);
        if (val != 0 && val != 1 && val != 2 && val != 5 && val != 10 && val != 32) {
            std::string cvar = "%ilit_" + std::to_string(TempVarCounter++);
            L.OS << "      " << cvar << " = arith.constant " << val << " : index\n";
            return cvar;
        }
        return name;
    }

    if (const auto *FL = dyn_cast<FloatingLiteral>(E)) {
        std::string varName = "%flit_" + std::to_string(TempVarCounter++);
        L.OS << "      " << varName << " = arith.constant "
             << FL->getValueAsApproximateDouble() << " : " << exprType(E) << "\n";
        return varName;
    }

    if (const auto *DRE = dyn_cast<DeclRefExpr>(E)) {
        return L.lookup(DRE->getDecl()->getNameAsString());
    }

    if (const auto *ME = dyn_cast<MemberExpr>(E)) {
        std::string baseName = "";
        if (const auto *BaseDRE = dyn_cast<DeclRefExpr>(ME->getBase()->IgnoreParenImpCasts()))
            baseName = BaseDRE->getDecl()->getNameAsString();
        std::string field = ME->getMemberNameInfo().getAsString();
        if (baseName == "blockIdx")  return "%b" + field;
        if (baseName == "threadIdx") return "%t" + field;
        if (baseName == "blockDim")  return "%bd" + field;
        if (baseName == "gridDim")   return "%gd" + field;
        return "%" + baseName;
    }

    if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(E)) {
        std::vector<std::string> indices;
        const Expr *current = E;
        while (const auto *curASE = dyn_cast<ArraySubscriptExpr>(current->IgnoreParenImpCasts())) {
            indices.insert(indices.begin(), translateExpr(curASE->getIdx(), L));
            current = curASE->getBase();
        }
        std::string arr = translateExpr(current, L);
        std::string v = "%" + std::to_string(TempVarCounter++);
        std::string elemType = exprType(E);
        std::string mty = L.lookupMemrefType(current, indices.size(), elemType);
        L.OS << "      " << v << " = memref.load " << arr << "[";
        for (size_t i = 0; i < indices.size(); i++) {
            if (i > 0) L.OS << ", ";
            L.OS << indices[i];
        }
        L.OS << "] : " << mty << "\n";
        return v;
    }

    if (const auto *BO = dyn_cast<BinaryOperator>(E)) {
        if (BO->getOpcode() == BO_Assign) {
            const Expr *LHS = BO->getLHS()->IgnoreParenImpCasts();
            if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(LHS)) {
                std::vector<std::string> indices;
                const Expr *current = LHS;
                while (const auto *curASE = dyn_cast<ArraySubscriptExpr>(current->IgnoreParenImpCasts())) {
                    indices.insert(indices.begin(), translateExpr(curASE->getIdx(), L));
                    current = curASE->getBase();
                }
                std::string arr = translateExpr(current, L);
                std::string val = translateExpr(BO->getRHS(), L);
                std::string elemType = exprType(BO->getRHS());
                std::string mty = L.lookupMemrefType(current, indices.size(), elemType);
                L.OS << "      memref.store " << val << ", " << arr << "[";
                for (size_t i = 0; i < indices.size(); i++) {
                    if (i > 0) L.OS << ", ";
                    L.OS << indices[i];
                }
                L.OS << "] : " << mty << "\n";
                return val;
            }
            if (const auto *DRE = dyn_cast<DeclRefExpr>(LHS)) {
                std::string name = DRE->getDecl()->getNameAsString();
                std::string val = translateExpr(BO->getRHS(), L);
                L.declare(name, val, exprType(BO->getRHS()), false);
                return val;
            }
        }
    }

    if (const auto *CAO = dyn_cast<CompoundAssignOperator>(E)) {
        const Expr *LHS = CAO->getLHS()->IgnoreParenImpCasts();
        if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(LHS)) {
            std::vector<std::string> indices;
            const Expr *current = LHS;
            while (const auto *curASE = dyn_cast<ArraySubscriptExpr>(current->IgnoreParenImpCasts())) {
                indices.insert(indices.begin(), translateExpr(curASE->getIdx(), L));
                current = curASE->getBase();
            }
            std::string arr = translateExpr(current, L);
            std::string rhs = translateExpr(CAO->getRHS(), L);
            std::string ty = exprType(CAO->getRHS());
            std::string mty = L.lookupMemrefType(current, indices.size(), ty);
            std::string v = "%" + std::to_string(TempVarCounter++);
            std::string old = "%" + std::to_string(TempVarCounter++);
            L.OS << "      " << old << " = memref.load " << arr << "[";
            for (size_t i = 0; i < indices.size(); i++) {
                if (i > 0) L.OS << ", ";
                L.OS << indices[i];
            }
            L.OS << "] : " << mty << "\n";
            L.OS << "      " << v << " = " << (isFloatLike(CAO->getType()) ? "arith.addf" : "arith.addi")
                 << " " << old << ", " << rhs << " : " << ty << "\n";
            L.OS << "      memref.store " << v << ", " << arr << "[";
            for (size_t i = 0; i < indices.size(); i++) {
                if (i > 0) L.OS << ", ";
                L.OS << indices[i];
            }
            L.OS << "] : " << mty << "\n";
            return v;
        }
        if (CAO->getOpcode() == BO_AddAssign) {
            std::string lhs = translateExpr(CAO->getLHS(), L);
            std::string rhs = translateExpr(CAO->getRHS(), L);
            std::string v = "%" + std::to_string(TempVarCounter++);
            std::string ty = exprType(CAO->getRHS());
            L.OS << "      " << v << " = " << (isFloatLike(CAO->getType()) ? "arith.addf" : "arith.addi")
                 << " " << lhs << ", " << rhs << " : " << ty << "\n";
            return v;
        }
    }

    if (const auto *BO = dyn_cast<BinaryOperator>(E)) {
        std::string lhs = translateExpr(BO->getLHS(), L);
        std::string rhs = translateExpr(BO->getRHS(), L);
        bool flt = isFloatLike(BO->getType()) || isFloatLike(BO->getLHS()->getType()) || isFloatLike(BO->getRHS()->getType());
        std::string ty = "index";
        if (flt) {
            ty = "f32";
            auto checkF16 = [&](const Expr *op) -> bool {
                const Expr *oe = op->IgnoreParenImpCasts();
                if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(oe)) {
                    if (const auto *BaseDRE = dyn_cast<DeclRefExpr>(ASE->getBase()->IgnoreParenImpCasts())) {
                        std::string name = BaseDRE->getDecl()->getNameAsString();
                        if (L.symbols.count(name) && L.symbols[name].type.find("f16") != std::string::npos) {
                            return true;
                        }
                    }
                }
                return false;
            };
            if (checkF16(BO->getLHS()) || checkF16(BO->getRHS())) ty = "f16";
            else {
                std::string lty = mlirType(BO->getLHS()->getType());
                std::string rty = mlirType(BO->getRHS()->getType());
                if (lty == "f16" || rty == "f16") ty = "f16";
                else if (lty == "f64" || rty == "f64") ty = "f64";
            }
        }
        std::string op;
        switch (BO->getOpcode()) {
            case BO_Add: op = flt ? "arith.addf" : "arith.addi"; break;
            case BO_Sub: op = flt ? "arith.subf" : "arith.subi"; break;
            case BO_Mul: op = flt ? "arith.mulf" : "arith.muli"; break;
            case BO_Div: op = flt ? "arith.divf" : "arith.divsi"; break;
            case BO_Rem: op = flt ? "arith.remf" : "arith.remsi"; break;
            case BO_LT:  op = flt ? "arith.cmpf olt," : "arith.cmpi slt,"; break;
            case BO_GT:  op = flt ? "arith.cmpf ogt," : "arith.cmpi sgt,"; break;
            case BO_LE:  op = flt ? "arith.cmpf ole," : "arith.cmpi sle,"; break;
            case BO_GE:  op = flt ? "arith.cmpf oge," : "arith.cmpi sge,"; break;
            case BO_EQ:  op = flt ? "arith.cmpf oeq," : "arith.cmpi eq,"; break;
            case BO_NE:  op = flt ? "arith.cmpf one," : "arith.cmpi ne,"; break;
            default: return lhs;
        }
        std::string v = "%" + std::to_string(TempVarCounter++);
        L.OS << "      " << v << " = " << op << " " << lhs << ", " << rhs << " : " << ty << "\n";
        return v;
    }

    if (const auto *UO = dyn_cast<UnaryOperator>(E)) {
        if (UO->getOpcode() == UO_Deref) {
            const Expr *sub = UO->getSubExpr()->IgnoreParenImpCasts();
            if (const auto *BO = dyn_cast<BinaryOperator>(sub)) {
                if (BO->getOpcode() == BO_Add) {
                    std::string arr = translateExpr(BO->getLHS(), L);
                    std::string idx = translateExpr(BO->getRHS(), L);
                    std::string v = "%" + std::to_string(TempVarCounter++);
                    std::string elemType = exprType(UO);
                    std::string mty = L.lookupMemrefType(BO->getLHS(), 1, elemType);
                    L.OS << "      " << v << " = memref.load " << arr << "[" << idx
                         << "] : " << mty << "\n";
                    return v;
                }
            }
        }
    }

    if (const auto *CO = dyn_cast<ConditionalOperator>(E)) {
        std::string cond = translateExpr(CO->getCond(), L);
        std::string trueVal = translateExpr(CO->getTrueExpr(), L);
        std::string falseVal = translateExpr(CO->getFalseExpr(), L);
        std::string ty = exprType(CO);
        std::string res = "%" + std::to_string(TempVarCounter++);
        L.OS << "      " << res << " = arith.select " << cond << ", "
             << trueVal << ", " << falseVal << " : " << ty << "\n";
        return res;
    }

    return "";
}

void dumpStmtAsMLIR(Stmt *S, CudaLauncher &L, raw_ostream &OS) {
    if (!S) return;

    if (auto *UO = dyn_cast<UnaryOperator>(S)) {
        if (UO->getOpcode() == UO_PostInc || UO->getOpcode() == UO_PreInc) return;
    }

    if (auto *BO = dyn_cast<BinaryOperator>(S)) {
        if (BO->getOpcode() == BO_Assign) {
            translateExpr(BO, L);
            return;
        }
    }

    if (auto *Ret = dyn_cast<ReturnStmt>(S)) {
        if (L.isKernel) {
            OS << "      gpu.return\n";
        } else if (Ret->getRetValue()) {
            std::string v = translateExpr(Ret->getRetValue(), L);
            OS << "      return " << v << " : " << exprType(Ret->getRetValue()) << "\n";
        } else {
            OS << "      return\n";
        }
        return;
    }

    if (auto *Asm = dyn_cast<GCCAsmStmt>(S)) {
        std::string asmStr = Asm->getAsmString();

        // PTX operand numbering: outputs first (0 .. numOuts-1), then inputs (numOuts .. numOuts+numIns-1)
        std::vector<std::string> ptxOps;
        std::vector<std::string> ptxOpTypes;
        for (unsigned i = 0; i < Asm->getNumOutputs(); i++) {
            const Expr *OE = Asm->getOutputExpr(i)->IgnoreParenImpCasts();
            ptxOps.push_back(translateExpr(const_cast<Expr *>(OE), L));
            ptxOpTypes.push_back(mlirType(OE->getType()));
        }
        for (unsigned i = 0; i < Asm->getNumInputs(); i++) {
            const Expr *IE = Asm->getInputExpr(i)->IgnoreParenImpCasts();
            ptxOps.push_back(translateExpr(const_cast<Expr *>(IE), L));
            ptxOpTypes.push_back(mlirType(IE->getType()));
        }

        auto ptxOp = [&](unsigned idx, const std::string &fallback) -> std::string {
            if (idx < ptxOps.size() && !ptxOps[idx].empty()) return ptxOps[idx];
            return fallback;
        };
        auto ptxTy = [&](unsigned idx, const std::string &fallback) -> std::string {
            if (idx < ptxOpTypes.size() && !ptxOpTypes[idx].empty()) return ptxOpTypes[idx];
            return fallback;
        };
        auto asI32 = [&](const std::string &val, const std::string &ty) -> std::string {
            if (ty == "i32") return val;
            std::string tmp = "%ptx_i32_" + std::to_string(TempVarCounter++);
            if (ty == "index") {
                std::string i64v = "%ptx_i64_" + std::to_string(TempVarCounter++);
                OS << "      " << i64v << " = arith.index_cast " << val << " : index to i64\n";
                OS << "      " << tmp << " = arith.trunci " << i64v << " : i64 to i32\n";
                return tmp;
            }
            if (ty == "i64") {
                OS << "      " << tmp << " = arith.trunci " << val << " : i64 to i32\n";
                return tmp;
            }
            return val;
        };
        auto bindOut0 = [&](const std::string &ssaVal, const std::string &ssaTy) {
            if (Asm->getNumOutputs() >= 1) {
                const Expr *OE = Asm->getOutputExpr(0)->IgnoreParenImpCasts();
                if (const auto *DRE = dyn_cast<DeclRefExpr>(OE)) {
                    if (const auto *VD = dyn_cast<VarDecl>(DRE->getDecl())) {
                        std::string vdTy = mlirType(VD->getType());
                        if (!vdTy.empty() && vdTy != ssaTy && vdTy == "index" && ssaTy == "i32") {
                            std::string conv = "%ptx_out_" + std::to_string(TempVarCounter++);
                            std::string ext64 = "%ptx_ext64_" + std::to_string(TempVarCounter++);
                            OS << "      " << ext64 << " = arith.extsi " << ssaVal << " : i32 to i64\n";
                            OS << "      " << conv << " = arith.index_cast " << ext64 << " : i64 to index\n";
                            L.declare(VD->getNameAsString(), conv, vdTy, false);
                            return;
                        }
                        L.declare(VD->getNameAsString(), ssaVal, vdTy.empty() ? ssaTy : vdTy, false);
                    }
                }
            }
        };

        std::string v = "%" + std::to_string(TempVarCounter++);

        if (asmStr.find("bar.sync") != std::string::npos ||
            asmStr.find("membar.") != std::string::npos) {
            OS << "      gpu.barrier\n";
            return;
        }

        if (asmStr.find("shfl.sync.") != std::string::npos) {
            std::string mode = "down";
            if (asmStr.find("shfl.sync.up") != std::string::npos) mode = "up";
            else if (asmStr.find("shfl.sync.bfly") != std::string::npos) mode = "bfly";
            else if (asmStr.find("shfl.sync.idx") != std::string::npos) mode = "idx";

            std::string srcVal = ptxOp(1, "%f0");
            std::string deltaI32 = "%shfl_off_" + std::to_string(TempVarCounter++);
            std::string widthI32 = "%shfl_w_" + std::to_string(TempVarCounter++);
            std::string valid = "%shfl_ok_" + std::to_string(TempVarCounter++);
            int deltaVal = 1;
            size_t pos = asmStr.find("0x");
            if (pos != std::string::npos) {
                pos = asmStr.find("0x", pos + 2);
                if (pos != std::string::npos) {
                    deltaVal = std::stoi(asmStr.substr(pos), nullptr, 0);
                }
            }
            OS << "      " << deltaI32 << " = arith.constant " << deltaVal << " : i32\n";
            OS << "      " << widthI32 << " = arith.constant " << WarpSize << " : i32\n";
            OS << "      " << v << ", " << valid << " = gpu.shuffle " << mode << " "
               << srcVal << ", " << deltaI32 << ", " << widthI32 << " : f32\n";
            bindOut0(v, "f32");
            return;
        }

        if (asmStr.find("fma.rn.f32") != std::string::npos) {
            std::string a = ptxOp(1, "%f0");
            std::string b = ptxOp(2, "%f0");
            std::string c = ptxOp(3, "%f0");
            std::string mul = "%" + std::to_string(TempVarCounter++);
            OS << "      " << mul << " = arith.mulf " << a << ", " << b << " : f32\n";
            OS << "      " << v << " = arith.addf " << mul << ", " << c << " : f32\n";
            bindOut0(v, "f32");
            return;
        }

        if (asmStr.find("fma.rn.f64") != std::string::npos) {
            std::string a = ptxOp(1, "%f0");
            std::string b = ptxOp(2, "%f0");
            std::string c = ptxOp(3, "%f0");
            std::string mul = "%" + std::to_string(TempVarCounter++);
            OS << "      " << mul << " = arith.mulf " << a << ", " << b << " : f64\n";
            OS << "      " << v << " = arith.addf " << mul << ", " << c << " : f64\n";
            bindOut0(v, "f64");
            return;
        }

        if (asmStr.find("add.f32") != std::string::npos) {
            OS << "      " << v << " = arith.addf " << ptxOp(1, "%f0") << ", " << ptxOp(2, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("sub.f32") != std::string::npos) {
            OS << "      " << v << " = arith.subf " << ptxOp(1, "%f0") << ", " << ptxOp(2, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("mul.f32") != std::string::npos) {
            OS << "      " << v << " = arith.mulf " << ptxOp(1, "%f0") << ", " << ptxOp(2, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }

        if (asmStr.find("add.s32") != std::string::npos || asmStr.find("add.u32") != std::string::npos) {
            std::string a = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            std::string b = asI32(ptxOp(2, "%c0"), ptxTy(2, "index"));
            OS << "      " << v << " = arith.addi " << a << ", " << b << " : i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("sub.s32") != std::string::npos || asmStr.find("sub.u32") != std::string::npos) {
            std::string a = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            std::string b = asI32(ptxOp(2, "%c0"), ptxTy(2, "index"));
            OS << "      " << v << " = arith.subi " << a << ", " << b << " : i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("mul.lo.s32") != std::string::npos || asmStr.find("mul.lo.u32") != std::string::npos) {
            std::string a = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            std::string b = asI32(ptxOp(2, "%c0"), ptxTy(2, "index"));
            OS << "      " << v << " = arith.muli " << a << ", " << b << " : i32\n";
            bindOut0(v, "i32");
            return;
        }

        if (asmStr.find("min.f32") != std::string::npos) {
            OS << "      " << v << " = arith.minimumf " << ptxOp(1, "%f0") << ", " << ptxOp(2, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("max.f32") != std::string::npos) {
            OS << "      " << v << " = arith.maximumf " << ptxOp(1, "%f0") << ", " << ptxOp(2, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("min.s32") != std::string::npos) {
            std::string a = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            std::string b = asI32(ptxOp(2, "%c0"), ptxTy(2, "index"));
            OS << "      " << v << " = arith.minsi " << a << ", " << b << " : i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("max.s32") != std::string::npos) {
            std::string a = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            std::string b = asI32(ptxOp(2, "%c0"), ptxTy(2, "index"));
            OS << "      " << v << " = arith.maxsi " << a << ", " << b << " : i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("min.u32") != std::string::npos) {
            std::string a = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            std::string b = asI32(ptxOp(2, "%c0"), ptxTy(2, "index"));
            OS << "      " << v << " = arith.minui " << a << ", " << b << " : i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("max.u32") != std::string::npos) {
            std::string a = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            std::string b = asI32(ptxOp(2, "%c0"), ptxTy(2, "index"));
            OS << "      " << v << " = arith.maxui " << a << ", " << b << " : i32\n";
            bindOut0(v, "i32");
            return;
        }

        if (asmStr.find("popc.b32") != std::string::npos) {
            std::string i32v = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            OS << "      " << v << " = math.ctpop " << i32v << " : i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("clz.b32") != std::string::npos) {
            std::string i32v = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            OS << "      " << v << " = math.ctlz " << i32v << " : i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("rcp.approx.f32") != std::string::npos) {
            OS << "      " << v << " = arith.divf %f1, " << ptxOp(1, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("sqrt.rn.f32") != std::string::npos) {
            OS << "      " << v << " = math.sqrt " << ptxOp(1, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("ex2.approx.f32") != std::string::npos) {
            OS << "      " << v << " = math.exp2 " << ptxOp(1, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("lg2.approx.f32") != std::string::npos) {
            OS << "      " << v << " = math.log2 " << ptxOp(1, "%f0") << " : f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("setp.lt.f32") != std::string::npos) {
            OS << "      " << v << " = arith.cmpf olt, " << ptxOp(1, "%f0") << ", " << ptxOp(2, "%f0") << " : f32\n";
            bindOut0(v, "i1");
            return;
        }

        if (asmStr.find("cvt.rn.f32.s32") != std::string::npos) {
            std::string i32v = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            OS << "      " << v << " = arith.sitofp " << i32v << " : i32 to f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("cvt.rn.f32.u32") != std::string::npos) {
            std::string i32v = asI32(ptxOp(1, "%c0"), ptxTy(1, "index"));
            OS << "      " << v << " = arith.uitofp " << i32v << " : i32 to f32\n";
            bindOut0(v, "f32");
            return;
        }
        if (asmStr.find("cvt.rzi.s32.f32") != std::string::npos) {
            OS << "      " << v << " = arith.fptosi " << ptxOp(1, "%f0") << " : f32 to i32\n";
            bindOut0(v, "i32");
            return;
        }
        if (asmStr.find("cvt.f16.f32") != std::string::npos) {
            OS << "      " << v << " = arith.truncf " << ptxOp(1, "%f0") << " : f32 to f16\n";
            bindOut0(v, "f16");
            return;
        }
        if (asmStr.find("cvt.f32.f16") != std::string::npos) {
            OS << "      " << v << " = arith.extf " << ptxOp(1, "%f0") << " : f16 to f32\n";
            bindOut0(v, "f32");
            return;
        }

        OS << "      // PTX_UNSUPPORTED: " << asmStr.substr(0, 40) << "\n";
        return;
    }

    if (auto *CE = dyn_cast<CallExpr>(S)) {
        translateExpr(CE, L);
        return;
    }

    if (auto *DS = dyn_cast<DeclStmt>(S)) {
        for (auto *D : DS->decls()) {
            if (auto *VD = dyn_cast<VarDecl>(D)) {
                std::string name = VD->getNameAsString();
                if (VD->hasAttr<CUDASharedAttr>()) {
                    QualType baseType = VD->getType();
                    uint64_t arrSize = 256;
                    if (const auto *CAT = dyn_cast<ConstantArrayType>(baseType.getTypePtr())) {
                        arrSize = CAT->getSize().getZExtValue();
                        baseType = CAT->getElementType();
                    } else if (baseType->isArrayType()) {
                        baseType = baseType->getAsArrayTypeUnsafe()->getElementType();
                    }
                    std::string elemTy = mlirType(baseType);
                    std::string fullMemrefTy =
                        "memref<" + std::to_string(arrSize) + "x" + elemTy + ", #gpu.address_space<workgroup>>";
                    L.declare(name, "%" + name, fullMemrefTy, true, 1);
                    OS << "      %" << name << " = memref.alloca() : " << fullMemrefTy << "\n";
                } else if (VD->hasInit()) {
                    std::string v = translateExpr(VD->getInit(), L);
                    int dims = pointerDepth(VD->getType());
                    if (dims == 0) dims = 1;
                    L.declare(name, v, mlirType(VD->getType()), false, dims);
                } else {
                    std::string t = mlirType(VD->getType());
                    std::string init = "%zero_" + name;
                    bool isFlt = (t == "f16" || t == "f32" || t == "f64");
                    OS << "      " << init << " = arith.constant " << (isFlt ? "0.0 : " : "0 : ") << t << "\n";
                    L.declare(name, init, t, false);
                }
            }
        }
        return;
    }

    if (auto *If = dyn_cast<IfStmt>(S)) {
        std::string cond = translateExpr(If->getCond(), L);
        if (isBooleanExpr(If->getCond())) {
            OS << "      scf.if " << cond << " {\n";
        } else {
            std::string c1 = "%cmp_" + std::to_string(TempVarCounter++);
            OS << "      " << c1 << " = arith.cmpi ne, " << cond << ", %c0 : index\n";
            OS << "      scf.if " << c1 << " {\n";
        }
        dumpStmtAsMLIR(If->getThen(), L, OS);
        OS << "      }";
        if (If->getElse()) {
            OS << " else {\n";
            dumpStmtAsMLIR(If->getElse(), L, OS);
            OS << "      }";
        }
        OS << "\n";
        return;
    }

    if (auto *While = dyn_cast<WhileStmt>(S)) {
        std::string varMlir = "%while_j_" + std::to_string(LoopCounter);
        const Expr *cond = While->getCond()->IgnoreParenImpCasts();
        std::string ub = "%c10";
        std::string cmpOp = "slt";
        if (const auto *BO = dyn_cast<BinaryOperator>(cond)) {
            ub = translateExpr(BO->getRHS(), L);
            if (BO->getOpcode() == BO_LT) cmpOp = "slt";
            else if (BO->getOpcode() == BO_NE) cmpOp = "ne";
        }
        OS << "      %while_result_" << LoopCounter << " = scf.while (" << varMlir << " = %c0) : (index) -> index {\n";
        OS << "        %cond_" << LoopCounter << " = arith.cmpi " << cmpOp << ", " << varMlir << ", " << ub << " : index\n";
        OS << "        scf.condition(%cond_" << LoopCounter << ") " << varMlir << " : index\n";
        OS << "      } do {\n";
        OS << "        ^bb0(%arg_j: index):\n";
        L.declare("j", "%arg_j", "index", false);
        dumpStmtAsMLIR(While->getBody(), L, OS);
        OS << "        %next_j_" << LoopCounter << " = arith.addi %arg_j, %c1 : index\n";
        OS << "        scf.yield %next_j_" << LoopCounter << " : index\n";
        OS << "      }\n";
        LoopCounter++;
        return;
    }

    if (auto *Sw = dyn_cast<SwitchStmt>(S)) {
        std::string cond = translateExpr(Sw->getCond(), L);
        SwitchCase *SC = Sw->getSwitchCaseList();
        std::vector<CaseStmt *> cases;
        DefaultStmt *defaultCase = nullptr;
        while (SC) {
            if (auto *CS = dyn_cast<CaseStmt>(SC)) cases.push_back(CS);
            else if (auto *DS = dyn_cast<DefaultStmt>(SC)) defaultCase = DS;
            SC = SC->getNextSwitchCase();
        }
        std::reverse(cases.begin(), cases.end());
        for (auto *CS : cases) {
            std::string caseVal = translateExpr(CS->getLHS(), L);
            std::string cmp = "%" + std::to_string(TempVarCounter++);
            OS << "      " << cmp << " = arith.cmpi eq, " << cond << ", " << caseVal << " : index\n";
            OS << "      scf.if " << cmp << " {\n";
            dumpStmtAsMLIR(CS->getSubStmt(), L, OS);
            OS << "      }\n";
        }
        if (defaultCase) {
            OS << "      // default\n";
            dumpStmtAsMLIR(defaultCase->getSubStmt(), L, OS);
        }
        return;
    }

    if (auto *For = dyn_cast<ForStmt>(S)) {
        std::string UB = "%N";
        if (const Expr *C = For->getCond())
            if (const auto *BO = dyn_cast<BinaryOperator>(C->IgnoreParenImpCasts()))
                UB = translateExpr(BO->getRHS(), L);

        CompoundAssignOperator *CAO = findAccumulation(For->getBody());
        std::string accVar = "";
        std::string accType = "f32";
        const Expr *accRhsExpr = nullptr;
        if (CAO) {
            if (const auto *DRE = dyn_cast<DeclRefExpr>(CAO->getLHS()->IgnoreParenImpCasts()))
                accVar = DRE->getDecl()->getNameAsString();
            accType = exprType(CAO->getRHS());
            accRhsExpr = CAO->getRHS();
        } else if (For->getBody()) {
            std::function<BinaryOperator *(Stmt *)> findAssignAdd = [&](Stmt *st) -> BinaryOperator * {
                if (!st) return nullptr;
                if (auto *b = dyn_cast<BinaryOperator>(st)) {
                    if (b->getOpcode() == BO_Assign) {
                        if (auto *rbo = dyn_cast<BinaryOperator>(b->getRHS()->IgnoreParenImpCasts())) {
                            if (rbo->getOpcode() == BO_Add) return b;
                        }
                    }
                }
                for (Stmt *ch : st->children()) {
                    if (auto *found = findAssignAdd(ch)) return found;
                }
                return nullptr;
            };
            if (auto *abo = findAssignAdd(For->getBody())) {
                if (auto *lhsDRE = dyn_cast<DeclRefExpr>(abo->getLHS()->IgnoreParenImpCasts())) {
                    accVar = lhsDRE->getDecl()->getNameAsString();
                    auto *rbo = cast<BinaryOperator>(abo->getRHS()->IgnoreParenImpCasts());
                    accRhsExpr = rbo->getRHS();
                    accType = L.symbols.count(accVar) ? L.symbols[accVar].type : exprType(rbo->getRHS());
                }
            }
        }

        std::string ivName = "%iv_" + std::to_string(LoopCounter++);
        L.declare("k", ivName, "index", false);
        L.declare("iv", ivName, "index", false);

        if (For->getInit()) {
            if (auto *DS = dyn_cast<DeclStmt>(For->getInit())) {
                for (auto *D : DS->decls()) {
                    if (auto *VD = dyn_cast<VarDecl>(D)) {
                        if (VD->hasInit()) {
                            std::string initVal = translateExpr(VD->getInit(), L);
                            std::string vty = mlirType(VD->getType());
                            if (vty == "i32") {
                                std::string idxV = "%for_init_idx_" + std::to_string(TempVarCounter++);
                                OS << "      " << idxV << " = arith.index_cast " << initVal << " : i32 to index\n";
                                L.declare(VD->getNameAsString(), idxV, "index", false);
                            } else {
                                L.declare(VD->getNameAsString(), initVal, vty, false);
                            }
                        }
                    }
                }
            }
        }

        if (!accVar.empty() && accRhsExpr) {
            std::string init = "%init_" + accVar;
            std::string iter = "%iter_" + accVar;
            std::string zeroLit = (accType == "f16") ? "0.0 : f16" : (accType == "f64") ? "0.0 : f64" : "0.0 : f32";
            OS << "      " << init << " = arith.constant " << zeroLit << "\n";
            OS << "      %acc_result = scf.for " << ivName << " = %c0 to " << UB << " step %c1 iter_args("
               << iter << " = " << init << ") -> (" << accType << ") {\n";
            L.declare(accVar, iter, accType, false);
            std::string inner = translateExpr(accRhsExpr, L);
            OS << "        %new_sum = arith.addf " << iter << ", " << inner << " : " << accType << "\n";
            OS << "        scf.yield %new_sum : " << accType << "\n";
            OS << "      }\n";
            L.declare(accVar, "%acc_result", accType, false);
        } else {
            OS << "      scf.for " << ivName << " = %c0 to " << UB << " step %c1 {\n";
            dumpStmtAsMLIR(For->getBody(), L, OS);
            OS << "      }\n";
        }
        return;
    }

    for (Stmt *C : S->children()) {
        if (C && isa<Expr>(C)) translateExpr(cast<Expr>(C), L);
        else dumpStmtAsMLIR(C, L, OS);
    }
}

static bool bodyEndsWithReturn(Stmt *Body) {
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(Body)) {
        if (!CS->body_empty() && isa<ReturnStmt>(CS->body_back())) return true;
    }
    return false;
}

class CudaLaunchVisitor : public RecursiveASTVisitor<CudaLaunchVisitor> {
public:
    explicit CudaLaunchVisitor(ASTContext *Context) : Context(Context) {}

    void emitKernelToBuffer(FunctionDecl *FD) {
        if (!FD || !FD->hasBody()) return;
        bool isDevice = FD->hasAttr<CUDADeviceAttr>() && !FD->hasAttr<CUDAGlobalAttr>();
        bool isGlobal = FD->hasAttr<CUDAGlobalAttr>();
        if (!isDevice && !isGlobal) return;

        std::string kernelName = FD->getNameAsString();
        if (EmittedFunctions.count(kernelName)) return;
        EmittedFunctions.insert(kernelName);

        std::string buffer;
        llvm::raw_string_ostream BufOS(buffer);
        TempVarCounter = 0;
        LoopCounter = 0;

        BufOS << (isGlobal ? "    gpu.func @" : "    func.func @") << kernelName << "(";
        CudaLauncher L(BufOS, isGlobal);
        bool first = true;
        for (auto *Param : FD->parameters()) {
            std::string pname = Param->getNameAsString();
            std::string ptype;
            bool isMemref = false;
            int dims = 1;
            if (Param->getType()->isPointerType()) {
                dims = pointerDepth(Param->getType());
                if (dims == 0) dims = 1;
                QualType baseT = Param->getType();
                for (int i = 0; i < dims; i++) baseT = baseT->getPointeeType();
                std::string elem = mlirType(baseT);
                ptype = memrefType(dims, elem);
                isMemref = true;
            } else {
                ptype = mlirType(Param->getType());
            }
            if (!first) BufOS << ", ";
            first = false;
            BufOS << "%" << pname << ": " << ptype;
            L.declare(pname, "%" + pname, ptype, isMemref, dims);
        }
        BufOS << ")";
        if (isGlobal) {
            BufOS << " kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [64, 1, 1]>} {\n";
        } else {
            BufOS << " -> " << mlirType(FD->getReturnType()) << " {\n";
        }

        BufOS << "      %c0 = arith.constant 0 : index\n";
        BufOS << "      %c1 = arith.constant 1 : index\n";
        BufOS << "      %c2 = arith.constant 2 : index\n";
        BufOS << "      %c5 = arith.constant 5 : index\n";
        BufOS << "      %c10 = arith.constant 10 : index\n";
        BufOS << "      %c32 = arith.constant 32 : index\n";
        BufOS << "      %f0 = arith.constant 0.0 : f32\n";
        BufOS << "      %f1 = arith.constant 1.0 : f32\n";

        if (isGlobal) {
            BufOS << "      %bx = gpu.block_id x\n";
            BufOS << "      %by = gpu.block_id y\n";
            BufOS << "      %bz = gpu.block_id z\n";
            BufOS << "      %tx = gpu.thread_id x\n";
            BufOS << "      %ty = gpu.thread_id y\n";
            BufOS << "      %tz = gpu.thread_id z\n";
            BufOS << "      %bdx = gpu.block_dim x\n";
            BufOS << "      %bdy = gpu.block_dim y\n";
            BufOS << "      %bdz = gpu.block_dim z\n";
            BufOS << "      %gdx = gpu.grid_dim x\n";
            BufOS << "      %gdy = gpu.grid_dim y\n";
            BufOS << "      %gdz = gpu.grid_dim z\n";
        }

        dumpStmtAsMLIR(FD->getBody(), L, BufOS);

        if (!bodyEndsWithReturn(FD->getBody())) {
            BufOS << (isGlobal ? "      gpu.return\n" : "      return\n");
        }
        BufOS << "    }\n";
        BufOS.flush();
        FunctionBodies.push_back(buffer);
    }

    bool VisitFunctionDecl(FunctionDecl *FD) {
        if (FD->getTemplatedKind() == FunctionDecl::TK_FunctionTemplate) return true;
        std::string fname = FD->getNameAsString();
        if (fname == "atomicAdd" || fname == "__syncthreads" || fname == "__syncwarp")
            return true;
        if (FD->hasAttr<CUDAGlobalAttr>() || FD->hasAttr<CUDADeviceAttr>()) {
            if (!FD->hasBody() && FD->hasAttr<CUDADeviceAttr>() && !FD->hasAttr<CUDAGlobalAttr>()) {
                if (!EmittedFunctions.count(fname)) {
                    EmittedFunctions.insert(fname);
                    std::string decl = "    func.func private @" + fname + "(";
                    for (unsigned i = 0; i < FD->getNumParams(); i++) {
                        if (i > 0) decl += ", ";
                        decl += mlirType(FD->getParamDecl(i)->getType());
                    }
                    decl += ") -> " + mlirType(FD->getReturnType()) + "\n";
                    FunctionBodies.insert(FunctionBodies.begin(), decl);
                }
            } else {
                emitKernelToBuffer(FD);
            }
        }
        return true;
    }

    bool VisitFunctionTemplateDecl(FunctionTemplateDecl *FTD) {
        if (!FTD->getTemplatedDecl()->hasAttr<CUDAGlobalAttr>()) return true;
        for (auto *Spec : FTD->specializations()) {
            emitKernelToBuffer(Spec);
        }
        return true;
    }

private:
    ASTContext *Context;
};

class CudaLaunchConsumer : public ASTConsumer {
public:
    explicit CudaLaunchConsumer(ASTContext *Context) : Visitor(Context) {}
    void HandleTranslationUnit(ASTContext &Context) override {
        Visitor.TraverseDecl(Context.getTranslationUnitDecl());
    }

private:
    CudaLaunchVisitor Visitor;
};

class CudaLaunchAction : public ASTFrontendAction {
public:
    std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &CI, StringRef InFile) override {
        return std::make_unique<CudaLaunchConsumer>(&CI.getASTContext());
    }
};

int main(int argc, const char **argv) {
    auto ExpectedParser = CommonOptionsParser::create(argc, argv, MyToolCategory);
    if (!ExpectedParser) {
        llvm::errs() << llvm::toString(ExpectedParser.takeError());
        return 1;
    }
    WarpSize = WarpSizeOpt;
    ClangTool Tool(ExpectedParser->getCompilations(), ExpectedParser->getSourcePathList());
    Tool.appendArgumentsAdjuster(clang::tooling::getInsertArgumentAdjuster(
        {"-x", "cuda", "--cuda-gpu-arch=sm_70", "--cuda-path=/tmp", "-nocudainc", "-nocudalib"},
        clang::tooling::ArgumentInsertPosition::BEGIN));
    int ret = Tool.run(newFrontendActionFactory<CudaLaunchAction>().get());

    if (!FunctionBodies.empty()) {
        llvm::outs() << "// Target warp size: " << WarpSize << "\n";
        llvm::outs() << "module attributes {gpu.container_module} {\n";
        llvm::outs() << "  gpu.module @ugpu_kernels {\n";
        for (const auto &body : FunctionBodies) {
            llvm::outs() << body;
        }
        llvm::outs() << "  }\n";
        llvm::outs() << "}\n";
    }
    return ret;
}