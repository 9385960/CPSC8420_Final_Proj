import numpy as np
import heapq

class SCO_SVM():

	def __init__(self, max_iterations = 1000, tol = 1e-4):
		self.max_iterations = max_iterations
		self.tol = tol

	def _update_coord(self, l):
		kll = self.kernel(self.X[l],self.X[l])

		# slope is 1 in this case and maximizing objective will be done when alpha is C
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
				Increasing.append([self.res[i]])
			if classify[1]:
				Decreasing.append([self.res[i]])
		
		heapq.heapify_max(Increasing)
		heapq.heapify(Decreasing)

		return (Increasing[0], Decreasing[0])

	def _update_residuals(self, l, m, dal, dam, db, kll, kmm, klm):
		#compute update for lth and mth residual since the kernel evaluation was performed previously

		self.res[l] = self.res[l]-self.y[l]*kll*dal-self.y[m]*klm*dam-db
		self.res[m] = self.res[m]-self.y[l]*klm*dal-self.y[m]*kmm*dam-db

		for i in range(len(self.res)):
			if i == l or i == m:
				continue

			self.res[i] = self.res[i] - self.y[l]*self.kernel(self.X[i],self.X[l])*dal-self.y[m]*self.kernel(self.X[i],self.X[m])*dam-db
	
	def _init_residuals(self):
		self.res = np.zeros(len(self.alpha))
		for i in range(len(self.res)):
			s = 0
			for j in range(len(self.res)):
				s += self.alpha[j]*self.y[j]*self.kernel(self.X[i], self.X[j])
			
			self.res[i] = self.y[i] - s - b


	def _update_pair(self, l , m):
		numerator = self.y[l]*(self.res[l]-self.res[m])

		kll = self.kernel(self.X[l],self.X[l])
		kmm = self.kernel(self.X[m],self.X[m])
		klm = self.kernel(self.X[l],self.X[m])

		denominator = kll+kmm-2*klm

		#TODO handle case where denominator is 0

		alpha_l_p = self.alpha[l] + numerator/denominator

		a = self.y[m]*self.y[l]*self.alpha[m]+self.alpha[l]

		b = self.alpha[l]+self.y[m]*self.y[l]*(self.alpha[m]-C)

		L = max(0, min(a,b))
		H = min(C, max(a,b))

		alpha_l_p = min(H,max(L,alpha_l_p))
		alpha_m_p = self.alpha[m] + self.y[m]*self.y[l]*self.alpha[l]-self.y[m]*self.y[l]*alpha_l_p
		return (alpha_l_p, alpha_m_p, kll, kmm, klm)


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

			dal = self.alpha_l_p - self.alpha[l]
			dam = self.alpha_m_p - self.alpha[m]

			#TODO Implement update for b
			#TODO Check the update actually moves alpha l and alpha m

			self.alpha[l] = alpha_l_p
			self.alpha[m] = alpha_m_p
			self._update_residuals(l,m,dal,dam,0,kll,kmm,klm)

	def predict(self, x):
		#TODO implement the 
		pass

class PROJ_SVM():

	def __init__(self, max_iterations = 1000, tol = 1e-4):
		pass

	def _compute_gradient(self):
		pass

	def _project_gradient(self):
		pass

	def fit(self):
		pass

	def predict(self):
		pass