#include "proj_menu.h"

#include "menu.h"
#include "npu_selftest.h"

namespace {

const MenuItem kLabItems[] = {
    MENU_ITEM('n', "run NPU self test (FC / BMM vs TFLM)", npu_selftest),
    MENU_END,
};

const Menu kLabMenu = {
    "Lab : Self Test",
    "lab",
    kLabItems,
};

}  // namespace

void lab_menu_run(void) { menu_run(&kLabMenu); }
