// Running the lockstep Betaflight and lockstep_fly from a fit (tools/betaflight/lockstep_fly.cpp):
// the SITL started in its configured directory and stopped by its process id (by name, a pkill would
// also match the fit's own command line, which names the SITL). Header-only, Linux.
#pragma once

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>

namespace aigp {
namespace sysid {

struct Lockstep {
    std::string sitl, work, fly, scratch;   // the SITL's ELF, its directory, lockstep_fly, a scratch directory

    pid_t start() const {
        const pid_t pid = fork();
        if (pid == 0) {
            if (chdir(work.c_str()) != 0) _exit(127);
            const int fd = open((scratch + "/sitl.log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0) dup2(fd, 1), dup2(fd, 2);
            execl(sitl.c_str(), sitl.c_str(), static_cast<char*>(nullptr));
            _exit(127);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));   // its boot, on the real clock
        return pid;
    }
    static void stop(pid_t pid) {
        if (pid <= 0) return;
        kill(pid, SIGTERM);
        for (int k = 0; k < 50 && waitpid(pid, nullptr, WNOHANG) == 0; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
    }
    // one flight: the SITL afresh, lockstep_fly with `args`, its output to scratch/fly.log; true on success
    bool run(const std::string& args) const {
        const pid_t p = start();
        const int rc = std::system(("'" + fly + "' " + args + " > '" + scratch + "/fly.log' 2>&1").c_str());
        stop(p);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        return rc == 0;
    }
};

}  // namespace sysid
}  // namespace aigp
