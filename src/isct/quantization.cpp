// +-------------------------------------------------------------------------
// | quantization.h
// | 
// | Author: Gilbert Bernstein
// +-------------------------------------------------------------------------
// | COPYRIGHT:
// |    Copyright Gilbert Bernstein 2013
// |    See the included COPYRIGHT file for further details.
// |    
// |    This file is part of the Cork library.
// |
// |    Cork is free software: you can redistribute it and/or modify
// |    it under the terms of the GNU Lesser General Public License as
// |    published by the Free Software Foundation, either version 3 of
// |    the License, or (at your option) any later version.
// |
// |    Cork is distributed in the hope that it will be useful,
// |    but WITHOUT ANY WARRANTY; without even the implied warranty of
// |    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// |    GNU Lesser General Public License for more details.
// |
// |    You should have received a copy 
// |    of the GNU Lesser General Public License
// |    along with Cork.  If not, see <http://www.gnu.org/licenses/>.
// +-------------------------------------------------------------------------
#include "quantization.h"
#include "prelude.h"

// Called from the Triangle library (compiled with -fexceptions) instead of
// exit() when it hits an internal error.
extern "C" void cork_triangle_exit(int status)
{
    throw CorkRobustnessError("Triangle library failed with status " +
                              std::to_string(status));
}

namespace Quantization {

double MAGNIFY = 1.0;
double RESHRINK = 1.0;
int PERTURB_LEVEL = 0;

} // end namespace Quantization

