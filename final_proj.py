import numpy as np
import heapq

class SCO_SVM():

	def __init__(self, max_iterations = 1000, tol = 1e-4):
		self.max_iterations = max_iterations
		self.tol = tol

	def _update_coord(self, l):
		kll = self.kernel(self.X[l],self.X[l])

		# slope is -1 in this case and minimizing objective will be done when alpha is C
		if kll == 0:
			return self.C

		s = 0
		for i in range(len(self.alpha)):
			if i == l:
				continue
			s += self.alpha[i] * self.y[i] * self.y[l] * self.kernel(self.X[i],self.X[l])
		
		a = (1/kll)*(1-s)

		if a < 0:
			return 0
		elif a > self.C:
			return self.C
		else:
			return a

	def fit(self, X, y, kernel, C = 1):
		self.kernel = kernel
		self.alpha = np.zeros(len(y))
		self.C = C
		self.X = X
		self.y=y

		for i in range(self.max_iterations):
			alpha_previous = self.alpha.copy()
			for j in range(len(self.alpha)):
				self.alpha[j] = self._update_coord(j)
			diff = self.alpha - alpha_previous
			if np.max(np.abs(diff)) <= self.tol:
				break

	def predict(self, x):
		s = 0
		for i in range(len(self.alpha)):
			#Small optimization to avoid unecessary kernel evaluations when alpha is 0 anyway
			if self.alpha[i] == 0:
				continue
			s += self.alpha[i]*self.y[i]*self.kernel(self.X[i], x)
		
		if s >= 0:
			return 1
		else:
			return -1

class SMO_SVM():

	def __init__(self, max_iterations = 10000, tol = 1e-4):
		self.max_iterations = max_iterations
		self.tol = tol

	def _classify_point(self, i):
		#Will return boolean if [Increaseing, Decreasing] is possible
		if self.y[i] == 1:
			if self.alpha[i] == 0:
				return [True, False]
			elif self.alpha[i] == self.C:
				return [False, True]
			else:
				return [True, True]
		else:
			if self.alpha[i] == 0:
				return [False, True]
			elif self.alpha[i] == self.C:
				return [True, False]
			else:
				return [True, True]

	def _get_optimal_pair(self):
		Increasing = []
		Decreasing = []

		for i in range(len(self.alpha)):
			classify = self._classify_point(i)
			if classify[0]:
				Increasing.append((self.res[i],i))
			if classify[1]:
				Decreasing.append((self.res[i],i))
		
		heapq.heapify_max(Increasing)
		heapq.heapify(Decreasing)

		return (Increasing[0], Decreasing[0])

	def _update_residuals(self, l, m, dal, dam, kll, kmm, klm):
		#compute update for lth and mth residual since the kernel evaluation was performed previously

		self.res[l] = self.res[l]-self.y[l]*kll*dal-self.y[m]*klm*dam
		self.res[m] = self.res[m]-self.y[l]*klm*dal-self.y[m]*kmm*dam

		for i in range(len(self.res)):
			if i == l or i == m:
				continue

			self.res[i] = self.res[i] - self.y[l]*self.kernel(self.X[i],self.X[l])*dal-self.y[m]*self.kernel(self.X[i],self.X[m])*dam
	
	def _init_residuals(self):
		self.res = np.zeros(len(self.alpha))
		for i in range(len(self.res)):
			s = 0
			for j in range(len(self.res)):
				s += self.alpha[j]*self.y[j]*self.kernel(self.X[i], self.X[j])
			
			self.res[i] = self.y[i] - s - self.b


	def _update_pair(self, l , m):

		#Compute the feasible bounds for the update step
		a = self.y[m]*self.y[l]*self.alpha[m]+self.alpha[l]

		b = self.alpha[l]+self.y[m]*self.y[l]*(self.alpha[m]-self.C)

		L = max(0, min(a,b))
		H = min(self.C, max(a,b))


		numerator = self.y[l]*(self.res[l]-self.res[m])

		kll = self.kernel(self.X[l],self.X[l])
		kmm = self.kernel(self.X[m],self.X[m])
		klm = self.kernel(self.X[l],self.X[m])

		denominator = kll+kmm-2*klm

		#Check the special case where the denominator would be 0
		if denominator == 0:
			g = -self.y[l]*(self.res[l]-self.res[m])

			if g < 0:
				alpha_l_p = H
				alpha_m_p = self.alpha[m] + self.y[m]*self.y[l]*self.alpha[l]-self.y[m]*self.y[l]*alpha_l_p
				return (alpha_l_p, alpha_m_p, kll, kmm, klm)
			elif g > 0 :
				alpha_l_p = L
				alpha_m_p = self.alpha[m] + self.y[m]*self.y[l]*self.alpha[l]-self.y[m]*self.y[l]*alpha_l_p
				return (alpha_l_p, alpha_m_p, kll, kmm, klm)
			else:
				return (self.alpha[l], self.alpha[m], kll, kmm, klm)
			

		alpha_l_p = self.alpha[l] + numerator/denominator

		
		alpha_l_p = min(H,max(L,alpha_l_p))
		alpha_m_p = self.alpha[m] + self.y[m]*self.y[l]*self.alpha[l]-self.y[m]*self.y[l]*alpha_l_p
		return (alpha_l_p, alpha_m_p, kll, kmm, klm)
	
	def _compute_b(self):
		#We need to check for any alpha values between 0 and C
		num = 0
		b = 0

		for i in range(len(self.alpha)):
			if self.alpha[i] > 0 and self.alpha[i] < self.C:
				num += 1
				b += self.res[i]

		#Case where no free support vectors found will be bounded by the increasing/decreasing candidates
		#Return the midpoint of the bounds
		if num == 0:
			coord1, coord2 = self._get_optimal_pair()
			return (coord1[0] + coord2[0]) / 2

		return b/num

	def fit(self, X, y, kernel, C = 1):
		self.kernel = kernel
		self.alpha = np.zeros(len(y))
		self.C = C
		self.X = X
		self.y=y
		self.b = 0

		self._init_residuals()

		for i in range(self.max_iterations):
			coord1, coord2 = self._get_optimal_pair()
			res1 = coord1[0]
			res2=coord2[0]

			if res1-res2 < self.tol:
				break

			l = coord1[1]
			m = coord2[1]

			alpha_l_p, alpha_m_p, kll, kmm, klm = self._update_pair(l,m)

			dal = alpha_l_p - self.alpha[l]
			dam = alpha_m_p - self.alpha[m]

			self.alpha[l] = alpha_l_p
			self.alpha[m] = alpha_m_p
			self._update_residuals(l,m,dal,dam,kll,kmm,klm)
		
		self.b = self._compute_b()

	def predict(self, x):
		s = 0

		for i in range(len(self.alpha)):
			#Small optimization to avoid unecessary kernel evaluations when alpha is 0 anyway
			if self.alpha[i] == 0:
				continue
			s += self.alpha[i]*self.y[i]*self.kernel(self.X[i],x)
		
		result = s + self.b
		if result >= 0:
			return 1
		else:
			return -1

class PROJ_SVM():

	def __init__(self, max_iterations = 1000, tol = 1e-4, accelerated = False):
		self.max_iterations = max_iterations
		self.tol = tol
		self.accelerated = accelerated

	def _compute_gradient(self, Q, alpha):
		grad = Q@alpha - 1
		return grad

	def _project_gradient(self, z, nu):
		shifted = z - nu*self.y
		candidate = np.clip(shifted, 0, self.C)
		residual = np.dot(candidate, self.y)

		return candidate, residual

	def _bisection(self, z, tol = 1e-10):
		#initialize bounds
		#use a label mask
		y = self.y
		c = self.C
		nu_min = min(z[y == 1].min() - c, (-z[y == -1]).min())
		nu_max = max(z[y == 1].max(), (c - z[y == -1]).max())
		max_iterations = 1000

		for i in range(max_iterations):
			nu = (nu_min + nu_max)/2
			candidate, residual = self._project_gradient(z, nu)

			if abs(residual) < tol:
				return candidate

			if residual > 0:
				nu_min = nu
			else:
				nu_max = nu

		raise RuntimeError("Bisection failed to converge")

	def fit(self, X, y, kernel, C = 1):
		self.X = X
		self.y = np.asarray(y)
		self.kernel = kernel
		self.C = C

		n = len(self.y)
		Q = np.zeros((n,n))
		for i in range(n):
			for j in range(n):
				Q[i,j] = self.y[i]*self.y[j]*kernel(X[i], X[j])

		#make step size depend on Q
		L = np.linalg.eigvalsh(Q)[-1]
		eta = 1.0 / L if L > 0 else 1.0

		alpha = np.zeros(n)
		p = alpha
		t = 1.0
		for i in range(self.max_iterations):
			z = p - eta * self._compute_gradient(Q, p)
			next_alpha = self._bisection(z)
			if self.accelerated:
				change = next_alpha - alpha
				if np.dot(p - next_alpha, change) > 0:
					#restart from the projected point
					t = 1.0
					p = next_alpha
				else:
					next_t = (1 + np.sqrt(1 + 4*t*t))/2
					p = next_alpha + ((t - 1)/next_t)*change
					t = next_t
			else:
				p = next_alpha
			alpha = next_alpha

		self.alpha = alpha


	def predict(self):
		pass
