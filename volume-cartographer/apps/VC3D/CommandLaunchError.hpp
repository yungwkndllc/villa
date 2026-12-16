#pragma once

#include <QString>

struct CommandLaunchError {
    enum Kind {
        Other,
        InvalidState,
        SegmentNotFound,
        VolumeNotFound,
        InputNotFound,
        RemoteVolume,
        ToolUnavailable,
        Busy,
        // A catalog surface still to be downloaded; the launch can be repeated after that.
        GeometryRemote,
    };

    Kind kind{Other};
    QString message;
};
