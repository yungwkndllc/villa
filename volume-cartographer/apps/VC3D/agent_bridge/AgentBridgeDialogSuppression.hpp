#pragma once

#include "LineAnnotationController.hpp"

// Bridge requests report errors through their reply, never in a dialog: held
// while one is dispatched, and while a deferred one resumes.
class ScopedLineAnnotationDialogSuppression {
public:
    explicit ScopedLineAnnotationDialogSuppression(LineAnnotationController* controller)
        : _controller(controller),
          _wasSuppressed(controller && controller->errorDialogsSuppressed())
    {
        if (_controller) {
            _controller->setErrorDialogsSuppressed(true);
        }
    }

    ~ScopedLineAnnotationDialogSuppression()
    {
        if (_controller) {
            _controller->setErrorDialogsSuppressed(_wasSuppressed);
        }
    }

private:
    LineAnnotationController* _controller;
    bool _wasSuppressed;
};
